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
#include <utility>

#include "calendar_plan.h"
#include "calendar_template.h"
#include "common/unified_log.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/calendar_prefix.h"

namespace simpler::percounter {

namespace {

using namespace range_calendar_detail;

class CalendarOffsets {
public:
    template <typename T>
    uint32_t reserve(size_t count, uint32_t alignment = alignof(T)) {
        if (!count || !valid) return 0;
        const uint64_t offset = (uint64_t{size} + alignment - 1) & ~(uint64_t{alignment} - 1);
        if (offset > UINT32_MAX || count > (UINT32_MAX - offset) / sizeof(T)) {
            valid = false;
            return 0;
        }
        size = offset + count * sizeof(T);
        return static_cast<uint32_t>(offset);
    }

    uint32_t size{};
    bool valid{true};
};

// Admission groups adjacent requests with equal headroom. A dimension whose
// worst-case demand fits the entire run needs no accounting here.
struct CapacityBatch {
    uint32_t first;
    uint32_t count;
    uint32_t room;
};

}  // namespace

void CalendarResources::add(const CalendarSource &source, const CalendarSpan &span, uint32_t references) {
    const uint64_t repeats = references;
    chain_count = std::max(chain_count, span.chain_count);
    credits += repeats * span.max_credits;
    deferred += repeats * span.max_deferred;
    fanins += repeats * span.fanin_count;
    barriers += repeats * span.barrier_count;
    active_slices += repeats * span.active_lanes;
    exclusive_urma_task_count += repeats * span.exclusive_urma_task_count;
    for (size_t k = 0; k < fusion_counts.size(); ++k)
        fusion_counts[k] += repeats * span.fusion_counts[k];
    for (size_t k = 0; k < sync_widths.size(); ++k)
        sync_widths[k] = std::max(sync_widths[k], source.sync_widths[k]);
    uses_cluster_input_share |= source.uses_cluster_input_share;
    has_task_timing |= source.has_task_timing;
    has_deferred_tasks |= source.has_deferred_tasks;
}

// Boundary reuse consumes the first eligible reservation and promotes the
// last unclaimed one into its place. This order is independent of addresses.
bool reserve_calendar_completion(
    const std::vector<CalendarSelection> &inputs, const CalendarResources &resources, uint32_t &count,
    CalendarUpload &upload
) {
    if (resources.credits <= CALENDAR_COUNT_MASK && resources.deferred <= 8) {
        count = resources.chain_count;
        return true;
    }
    // A change of compatible tail can concentrate either resource.
    uint64_t all_credits = 0, all_deferred = 0;
    for (const auto &input : inputs) {
        for (uint32_t i = 0; i < input.span->chain_count; ++i) {
            const auto demand = input.source->chains[input.span->first_chain + i].demand;
            all_credits += demand & CALENDAR_COUNT_MASK;
            all_deferred += demand >> 24;
        }
    }
    const uint32_t limits = (all_credits > CALENDAR_COUNT_MASK ? CALENDAR_COUNT_MASK : 0U) |
                            (all_deferred > 8 ? 8 * CALENDAR_DEFER_CREDIT : 0U);
    upload.split.resize(inputs.size());
    const uint32_t mask = (limits & CALENDAR_COUNT_MASK) | (limits >> 24 ? ~CALENDAR_COUNT_MASK : 0U);
    count = 0;
    std::vector<CapacityBatch> available, booked;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        const auto &span = *input.span;
        if (!span.chain_count) continue;
        const auto &links = input.source->links;
        if (links.steps.size() < uint64_t{span.first_member} + span.member_count) return false;
        auto &result = upload.split[i];
        const auto acquire = [&](uint32_t minimum, uint32_t &ticket, uint32_t &used) {
            const auto it = std::find_if(available.begin(), available.end(), [&](const auto &batch) {
                return calendar_chain_fits(limits - batch.room, minimum);
            });
            if (it == available.end()) {
                if (count == UINT32_MAX) return false;
                ticket = count++;
                return true;
            }
            ticket = it->first++;
            used = limits - it->room;
            const auto index = it - available.begin();
            --it->count;
            if (!available.back().count) {
                available.pop_back();
                return true;
            }
            auto &last = available.back();
            const CapacityBatch replacement{last.first + last.count - 1, 1, last.room};
            --last.count;
            if (!it->count) *it = replacement;
            else available.insert(available.begin() + index, replacement);
            if (!available.back().count) available.pop_back();
            return true;
        };
        // Each active tail owns exactly one reservation. A task may continue
        // a different prevalidated path when its preferred one has no room.
        std::vector<uint32_t> tails(span.member_count, UINT32_MAX);
        std::vector<uint32_t> assignment;
        assignment.reserve(span.member_count);
        for (uint32_t t = 0; t < span.member_count; ++t) {
            const auto &step = links.steps[span.first_member + t];
            uint32_t ordinal = UINT32_MAX;
            for (auto k = step.begin; k < step.end; ++k) {
                auto &tail = tails[links.tips[k]];
                if (tail == UINT32_MAX || !calendar_chain_fits(limits - booked[tail].room, step.demand)) continue;
                ordinal = tail;
                tail = UINT32_MAX;
                break;
            }
            if (ordinal == UINT32_MAX) {
                uint32_t ticket = 0, used = 0;
                if (!acquire(step.demand, ticket, used)) return false;
                ordinal = booked.size();
                booked.push_back({ticket, 1, limits - used});
                result.chains.emplace_back();
            }
            booked[ordinal].room -= step.demand & mask;
            auto &chain = result.chains[ordinal];
            if (!calendar_chain_fits(chain.demand, step.demand)) return false;
            chain.demand += step.demand;
            ++chain.end;
            tails[t] = ordinal;
            assignment.push_back(ordinal);
        }
        uint32_t end = 0;
        std::vector<uint32_t> next;
        for (auto &chain : result.chains) {
            next.push_back(end);
            end += chain.end;
            chain.end = end;
        }
        result.members.resize(end);
        std::vector<uint32_t> local(result.chains.size());
        for (uint32_t t = 0; t < span.member_count; ++t) {
            const auto &step = links.steps[span.first_member + t];
            const auto ordinal = assignment[t];
            const auto bit = step.demand >> 24 ? uint32_t{1} << (24 + (local[ordinal] >> 24)) : 0;
            local[ordinal] += step.demand;
            const uint32_t index = next[ordinal]++;
            result.members[index] = {step.task, local[ordinal] & CALENDAR_COUNT_MASK, bit};
        }
        booked.insert(booked.end(), available.begin(), available.end());
        std::sort(booked.begin(), booked.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        available.clear();
        for (auto batch : booked) {
            if (!available.empty() && available.back().room == batch.room) available.back().count += batch.count;
            else available.push_back(batch);
        }
        booked.clear();
    }
    return true;
}

// Encode relative task and dependency information once per selected Graph plan.
static bool encode_graph_bindings(CalendarSource &source, CalendarSpan &span) {
    using Kind = CalendarWaitKind;
    if (source.waits.size() > UINT32_MAX) return false;
    std::vector<CalendarGraphTask> tasks(span.task_count);
    std::vector<CalendarGraphWait> waits;
    for (uint32_t i = 0; i < span.task_count; ++i) {
        const auto &task = source.tasks[span.first_task + i];
        if (task.id != i || task.rows > UINT16_MAX) return false;
        auto &local = tasks[i];
        std::copy(task.bindings.begin(), task.bindings.end(), local.bindings);
        local.extra = task.extra_offset;
        local.mask = task.mask;
        local.sync_start = task.sync_start;
        local.rows = task.rows;
        local.timing_slot = task.timing_slot;
        local.predicate = task.has_predicate ? (task.rows > 1 ? 2 : 1) : 0;
        local.slot = task.counter.slot;
        local.target = task.counter.target;
        local.defer_bit = task.counter.defer_bit;
        local.may_defer = task.defer_flags;
        local.inline_wait = task.inline_wait;
        local.first_wait = waits.size();
        local.wait_count = task.wait_count;
        local.waits = task.waits_offset;
        local.barrier_count = task.barrier_wait_count;
        local.barrier_waits = task.barrier_wait_offset;
        for (uint32_t k = 0; k < task.wait_count + task.barrier_wait_count; ++k) {
            const auto &wait = source.waits[task.first_wait + k];
            CalendarGraphWait stored{wait.kind, wait.index, wait.target};
            if (wait.kind == Kind::FUSED_FANIN) {
                if (wait.index >= span.fusion_count) return false;
                const auto &group = source.fusions[span.first_fusion + wait.index];
                stored.index = group.slot;
                stored.target = (uint64_t{group.producer_count} << 32) | group.credits;
            }
            waits.push_back(stored);
        }
    }
    span.graph_wait_count = waits.size();
    for (uint32_t f = 0; f < span.fusion_count; ++f) {
        const auto &group = source.fusions[span.first_fusion + f];
        for (uint32_t m = 0; m < group.producer_count; ++m) {
            if (group.producers[m] >= span.task_count) return false;
            auto &task = tasks[group.producers[m]];
            task.fused = true;
            task.slot = group.slot;
            task.target = group.credits;
            if (group.defer_mask & (1u << m)) task.defer_bit = 1u << (24 + m);
        }
    }

    CalendarOffsets offsets;
    offsets.size = span.record_bytes;
    span.graph_tasks = offsets.reserve<CalendarGraphTask>(tasks.size());
    span.graph_waits = offsets.reserve<CalendarGraphWait>(waits.size());
    span.graph_exits = offsets.reserve<uint32_t>(span.exit_count);
    if (!offsets.valid || offsets.size > UINT32_MAX - span.first_byte) return false;
    span.record_bytes = offsets.size;
    const size_t end = span.first_byte + span.record_bytes;
    // The plan retains this allocation for the lifetime of the cache entry.
    source.rows.reserve(end);
    source.rows.resize(end);
    auto *records = source.rows.data() + span.first_byte;
    std::memcpy(records + span.graph_tasks, tasks.data(), tasks.size() * sizeof(CalendarGraphTask));
    if (!waits.empty()) std::memcpy(records + span.graph_waits, waits.data(), waits.size() * sizeof(CalendarGraphWait));
    if (span.exit_count)
        std::memcpy(
            records + span.graph_exits, source.exits.data() + span.first_exit, span.exit_count * sizeof(uint32_t)
        );
    return true;
}

bool encode_calendar_rows(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, bool standalone, CalendarSource &source,
    CalendarSpan &span
) {
    using Kind = CalendarImage::WaitKind;
    CalendarProtocol local;
    if (!plan.prepared && !prepare_calendar_protocol(phase, plan, clusters, local)) return false;
    const auto &prepared = plan.prepared ? *plan.prepared : local;
    const auto &layout = prepared.layout;
    const auto &waits = layout.barrier_waits;
    const auto n = phase.tasks.size();
    if (layout.worker_count != clusters * PLATFORM_CORES_PER_BLOCKDIM ||
        (source.workers && source.workers != layout.worker_count) || !waits.has_dimensions(plan.rows.size(), n) ||
        phase.task_ids.size() != n || n == 0 || plan.rows.empty() || plan.rows.size() != phase.execution_rows ||
        n > UINT32_MAX - source.tasks.size() || plan.rows.size() > UINT32_MAX - source.row_tasks.size())
        return false;
    source.workers = layout.worker_count;
    source.uses_cluster_input_share |= prepared.uses_cluster_input_share;
    const size_t end = prepared.barrier_count ? prepared.barrier_kinds_offset : prepared.prefix.size();
    const size_t bytes = end - layout.rows_offset;
    if (bytes > UINT32_MAX - source.rows.size()) return false;
    span.first_byte = source.rows.size();
    span.record_bytes = bytes;
    span.first_row = source.row_tasks.size();
    span.row_count = plan.rows.size();
    span.binding_count = layout.binding_count;
    span.first_lane = source.lanes.size();
    span.first_task = source.tasks.size();
    span.task_count = n;
    span.first_barrier = source.barriers.size();
    span.barrier_count = prepared.barrier_count;
    span.first_exit = source.exits.size();
    span.first_chain = source.chains.size();
    span.first_member = source.members.size();
    span.first_fusion = source.fusions.size();
    source.rows.insert(source.rows.end(), prepared.prefix.begin() + layout.rows_offset, prepared.prefix.begin() + end);
    if (standalone) {
        // The ordinary-only row and binding offsets precede every optional diagnostic table.
        CalendarOffsets offsets;
        offsets.reserve<CalendarHeader>(1);
        const auto rows = offsets.reserve<std::byte>(span.record_bytes, alignof(CalendarExecutionRow));
        offsets.reserve<CalendarBarrierKind>(span.barrier_count);
        span.standalone_bindings = offsets.reserve<CalendarDispatchLine>(1);
        if (!offsets.valid) return false;
        for (uint32_t i = 0; i < span.row_count; ++i) {
            const uint32_t delta = i * sizeof(CalendarExecutionRow);
            const auto row = calendar_resolve_row(prepared.row(i), rows + delta, span.standalone_bindings);
            std::memcpy(source.rows.data() + span.first_byte + delta, &row, sizeof(row));
        }
    }
    source.barriers.insert(source.barriers.end(), layout.barrier_schedule.begin(), layout.barrier_schedule.end());
    for (const auto &row : plan.rows)
        source.row_tasks.push_back(phase.task_ids[percounter_order_task_id(row.entry)]);
    span.exit_worker = source.workers;
    for (uint32_t w = 0; w < source.workers; ++w) {
        const auto first = plan.indices[w];
        const auto count = plan.indices[w + 1] - first;
        span.longest = std::max(span.longest, count);
        if (count && span.exit_worker == source.workers) span.exit_worker = w;
        span.active_lanes += count != 0;
        source.lanes.push_back({first, count});
        source.lane_flags.push_back((!count || layout.plain_workers[w]) ? CALENDAR_LANE_PLAIN_CALLS : 0);
    }
    std::vector<bool> skip(n);
    for (uint32_t t = 0; t < n; ++t) {
        const auto &task = phase.tasks[t];
        const auto observer = layout.completion_observers[t];
        skip[t] = observer == CompletionObserver::BarrierOnly;
        if (observer == CompletionObserver::PhaseExit && task.active_mask != 0)
            source.exits.push_back(phase.task_ids[t]);
        if (task.sync_start) {
            auto &width = source.sync_widths[task.is_mix ? 2 : task.core_type_index];
            width = std::max(width, static_cast<uint64_t>(task.block_num));
        }
        const auto credits = waits.fused_fanin_credits.empty() ? 0 : waits.fused_fanin_credits[t];
        if (!credits) continue;
        auto &group = source.fusions.emplace_back();
        const auto &inputs = waits.task_fanins[t];
        if (inputs.size() > group.producers.size()) return false;
        group.producer_count = inputs.size();
        group.credits = credits;
        ++span.fusion_counts[group.producer_count];
        group.slot = span.fanin_count++;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const uint32_t pred = inputs[i];
            if (pred >= t) return false;
            group.producers[i] = phase.task_ids[pred];
            group.defer_mask |= uint32_t{phase.tasks[pred].may_defer} << i;
            skip[pred] = true;
        }
    }
    span.exit_count = source.exits.size() - span.first_exit;
    span.fusion_count = source.fusions.size() - span.first_fusion;
    CalendarCompletionPlan counters;
    if (!CompletionChains{}.build(
            phase, skip, counters, source.chains, source.members, standalone ? nullptr : &source.links
        ))
        return false;
    span.chain_count = counters.slot_count;
    span.member_count = source.members.size() - span.first_member;
    for (size_t c = span.first_chain; c < source.chains.size(); ++c) {
        const auto value = source.chains[c].demand;
        span.max_credits = std::max(span.max_credits, value & CALENDAR_COUNT_MASK);
        span.max_deferred = std::max(span.max_deferred, value >> 24);
    }
    CalendarOffsets auxiliary;
    auxiliary.reserve<CalendarWait>(span.exit_count);
    span.use_count = span.exit_count;
    uint32_t group = 0;
    for (uint32_t t = 0; t < n; ++t) {
        const auto &shape = phase.tasks[t];
        auto &task = source.tasks.emplace_back();
        task.id = phase.task_ids[t];
        task.rows = static_cast<uint32_t>(shape.block_num) * shape.subtask_count;
        task.bindings = layout.binding_indexes[t];
        task.counter = counters.tasks[t];
        task.mask = shape.active_mask;
        task.sync_start = shape.sync_start;
        task.barrier_only = layout.completion_observers[t] == CompletionObserver::BarrierOnly;
        task.has_predicate = shape.has_predicate;
        task.defer_flags = shape.may_defer ? CALENDAR_MAY_DEFER : 0;
        if (deferred_vector_task(shape) && (layout.shared_urma_rows.empty() || !layout.shared_urma_rows[t])) {
            task.defer_flags |= CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
            ++span.exclusive_urma_task_count;
        }
        source.has_deferred_tasks |= task.mask && shape.may_defer;
        if (!shape.inline_completed && shape.timing_slot >= 0 && shape.timing_slot < NUM_TASK_TIMING_SLOTS) {
            task.timing_slot = shape.timing_slot;
            source.has_task_timing = true;
        }
        task.first_wait = source.waits.size();
        const auto add = [&](Kind kind, uint32_t index, uint32_t target = 0) {
            source.waits.push_back({0, kind, index, target});
        };
        const bool fused = !waits.fused_fanin_credits.empty() && waits.fused_fanin_credits[t];
        if (layout.polls_task_fanins[t]) {
            const auto &producers = waits.task_fanins[t];
            if (fused) add(Kind::FUSED_FANIN, group);
            else if (waits.summarized_fanins[t]) add(Kind::FANIN, span.fanin_count++, producers.size());
            for (uint32_t pred : producers) {
                if (pred >= t) return false;
                add(fused ? Kind::FUSED_PRODUCER : Kind::COMPLETION, phase.task_ids[pred]);
            }
            task.wait_count = source.waits.size() - task.first_wait;
            task.inline_wait = waits.has_inline_wait(t);
            if (!task.wait_count || (task.inline_wait && task.wait_count != 1)) return false;
        }
        group += fused;
        if (!layout.barrier_inputs.empty()) {
            for (uint32_t pred : layout.barrier_inputs[t]) {
                if (pred >= t) return false;
                const auto &producer = source.tasks[span.first_task + pred];
                if (!(producer.defer_flags & CALENDAR_MAY_DEFER)) continue;
                add(producer.barrier_only ? Kind::BARRIER_DEFER : Kind::COMPLETION, producer.id, producer.rows);
                ++task.barrier_wait_count;
            }
        }
        if (!task.inline_wait) task.waits_offset = auxiliary.reserve<CalendarWait>(task.wait_count);
        task.barrier_wait_offset = auxiliary.reserve<CalendarWait>(task.barrier_wait_count);
        for (uint32_t i = task.first_wait; i < source.waits.size(); ++i) {
            if (source.waits[i].kind != Kind::COMPLETION) continue;
            span.use_count += (task.inline_wait && i == task.first_wait) ?
                                  std::count_if(
                                      task.bindings.begin(), task.bindings.end(),
                                      [](auto index) {
                                          return index != UINT32_MAX;
                                      }
                                  ) :
                                  1;
        }
        if (phase.invocation >= 0 && !task.has_predicate)
            task.extra_offset = auxiliary.reserve<CalendarExecutionExtra>(1);
        else
            task.extra_offset =
                auxiliary.reserve<std::byte>(CALENDAR_PREFETCH_LINE_BYTES, CALENDAR_PREFETCH_LINE_BYTES);
    }
    span.auxiliary_bytes = auxiliary.size;
    if (!auxiliary.valid) return false;
    return span.longest != 0 && (phase.invocation < 0 || encode_graph_bindings(source, span));
}

static void merge_graph_lanes(
    CalendarSource::LaneSummary *totals, const CalendarLaneSlice *slices, const uint8_t *flags, uint32_t workers,
    const CalendarUpload::Span &shared
) {
    const uint32_t last = shared.last_span;
    const uint32_t sampled = shared.sampled;
    const uint32_t repetitions = shared.references;
    for (uint32_t w = 0; w < workers; ++w) {
        auto &lane = totals[w];
        const uint32_t rows = slices[w].count;
        const uint32_t active = rows != 0;
        lane.rows += rows * repetitions;
        lane.last_span = std::max(lane.last_span, active * last);
        lane.flags &= flags[w];
        lane.sampled |= active & sampled;
    }
}

bool layout_calendar(
    const std::vector<CalendarSelection> &inputs, const GraphPlanInput &graphs, uint32_t outer_count, uint32_t clusters,
    const CalendarSource::OrdinaryRecords &outer, bool pmu, CalendarUpload &upload, CalendarImage &image
) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const bool has_graph = graphs.invocation_count != 0;
    if (!clusters || clusters > PLATFORM_MAX_BLOCKDIM || inputs.size() > CALENDAR_COUNT_MASK - workers ||
        (has_graph && (!graphs.invocations || !graphs.templates || inputs.empty())) ||
        (!has_graph && inputs.size() > 1))
        return false;
    auto &header = image.header;
    header.worker_count = workers;
    header.boundary_count = inputs.empty() ? 0 : inputs.size() - 1;
    if (outer.positions.size() != inputs.size() || outer.order.size() != graphs.invocation_count ||
        outer.span_by_rank.size() != graphs.invocation_count || outer.boundaries.size() != header.boundary_count ||
        outer.lanes.size() != workers)
        return false;
    header.span_count = inputs.size();
    header.initial_graph_invocation = outer.initial_graph;
    upload.outer = &outer;
    upload.spans.resize(inputs.size());
    upload.lanes.resize(workers);
    image.instances.resize(graphs.invocation_count);
    uint32_t total_tasks = outer_count;
    for (size_t i = 0; i < graphs.invocation_count; ++i) {
        const auto &inv = graphs.invocations[i];
        if (inv.template_index >= graphs.template_count || inv.shell_task_id < 0 ||
            static_cast<uint64_t>(inv.shell_task_id) >= outer_count ||
            (i && inv.shell_task_id <= graphs.invocations[i - 1].shell_task_id))
            return false;
        const auto &body = graphs.templates[inv.template_index];
        const auto count = body.tasks.size();
        if (count > UINT32_MAX - total_tasks) return false;
        // Individual vectors are 64 B aligned. Each invocation starts on a 128 B boundary.
        const auto arguments = body.argument_bytes;
        const uint64_t mask = arguments ? alignof(CalendarDispatchLine) - 1 : 0;
        if (upload.graph_argument_bytes > UINT64_MAX - mask) return false;
        const uint64_t start = (upload.graph_argument_bytes + mask) & ~mask;
        if (arguments > UINT64_MAX - start) return false;
        image.instances[i] = {
            static_cast<uint32_t>(inv.shell_task_id), inv.template_index, total_tasks, static_cast<uint32_t>(count)
        };
        if (const auto index = outer.span_by_rank[i]; index != UINT32_MAX) {
            if (index >= inputs.size() || inputs[index].invocation != static_cast<int32_t>(i)) return false;
            upload.spans[index].argument_offset = start;
        }
        upload.graph_argument_bytes = start + arguments;
        total_tasks += count;
    }

    CalendarOffsets offsets;
    offsets.reserve<CalendarHeader>(1);
    image.task_count = total_tasks;
    image.fixed = &outer.bindings;
    if (has_graph) {
        header.outer_stride = outer.bindings.dispatch_stride;
        header.outer_bindings = offsets.reserve<CalendarDispatchLine>(
            outer.bindings.dispatch_stride / sizeof(CalendarDispatchLine) * CALENDAR_DISPATCH_REPLICAS
        );
        if (!outer.auxiliary.empty() &&
            offsets.reserve<std::byte>(outer.auxiliary.size(), CALENDAR_PREFETCH_LINE_BYTES) != outer.auxiliary_offset)
            return false;
    }
    header.patch_offset = offsets.reserve<CalendarGraphBinding>(graphs.invocation_count);
    uint64_t lines = has_graph ? outer.bindings.dispatch_stride / sizeof(CalendarDispatchLine) : 0;
    uint64_t sequence = 0;
    uint64_t boot_rows = uint64_t{outer.boot_boundary} * workers;
    bool ordinary_sampled = false;
    CalendarOffsets samples;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        if (!input.source || !input.span || input.source->workers != workers ||
            outer.positions[i].invocation != input.invocation)
            return false;
        const auto &span = *input.span;
        auto &placed = upload.spans[i];
        if (input.invocation >= 0) {
            const auto inv = static_cast<uint32_t>(input.invocation);
            if (inv >= graphs.invocation_count) return false;
            placed.base = image.instances[inv].body_base;
            if (i) ++lines;
            placed.bindings = lines * sizeof(CalendarDispatchLine);
            lines += (uint64_t{span.binding_count} + 1) / 2;
        } else {
            placed.bindings = outer.positions[i].bindings;
            placed.auxiliary = outer.positions[i].auxiliary;
            ordinary_sampled |= input.sample;
        }
        if (input.previous_use == UINT32_MAX) {
            placed.first_span = i;
            placed.rows = offsets.reserve<std::byte>(span.record_bytes, alignof(CalendarExecutionRow));
        } else {
            if (input.previous_use >= i || inputs[input.previous_use].span != &span) return false;
            placed.first_span = upload.spans[input.previous_use].first_span;
            placed.rows = upload.spans[placed.first_span].rows;
        }
        auto &shared = upload.spans[placed.first_span];
        ++shared.references;
        shared.last_span = i;
        shared.sampled |= input.sample;
        placed.sequence = sequence;
        sequence += span.longest;
        if (sequence > UINT32_MAX || !span.binding_count || (has_graph && span.exit_count > UINT16_MAX) ||
            lines > UINT32_MAX / sizeof(CalendarDispatchLine) / CALENDAR_DISPATCH_REPLICAS)
            return false;
        if (input.sample) {
            if (samples.size == 0) {
                samples.reserve<CalendarSampleHeader>(1);
                image.sample_offsets.resize(inputs.size());
            }
            image.sample_offsets[i] = samples.reserve<CalendarTiming>(span.row_count);
            if (!samples.valid || !span.row_count) return false;
        }
        if (outer.boot_finish || i < outer.boot_boundary) boot_rows += span.row_count;
    }

    // A lane's business rows cannot exceed the already checked sum of
    // per-span maxima (sequence). Keep the inner loop free of overflow branches.
    auto resources = outer.resources;
    std::array<CalendarSource::LaneSummary, PLATFORM_MAX_CORES> totals;
    std::copy(outer.lanes.begin(), outer.lanes.end(), totals.begin());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        const auto &shared = upload.spans[i];
        if (input.invocation < 0 || !shared.references) continue;
        const auto &span = *input.span;
        resources.add(*input.source, span, shared.references);
        const auto *slices = input.source->lanes.data() + span.first_lane;
        const auto *flags = input.source->lane_flags.data() + span.first_lane;
        merge_graph_lanes(totals.data(), slices, flags, workers, shared);
    }
    if (!reserve_calendar_completion(inputs, resources, image.completion.slot_count, upload)) return false;
    const uint64_t slots = resources.fanins + image.completion.slot_count + has_graph;
    if (slots > UINT32_MAX || resources.active_slices > UINT32_MAX || resources.barriers > UINT32_MAX) return false;
    image.fanin_slots = resources.fanins;
    image.active_slices = resources.active_slices;
    if (resources.exclusive_urma_task_count > image.task_count) return false;
    image.exclusive_urma_task_count = resources.exclusive_urma_task_count;
    image.sync_widths = resources.sync_widths;
    image.uses_cluster_input_share = resources.uses_cluster_input_share;
    image.has_task_timing = resources.has_task_timing;
    header.has_deferred_tasks = resources.has_deferred_tasks;
    for (size_t k = 0; k < resources.fusion_counts.size(); ++k)
        image.fusion_counts[k] = resources.fusion_counts[k];
    header.sample_bytes = samples.size;
    const bool split = !upload.split.empty();
    if (has_graph && image.completion.slot_count) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto &placed = upload.spans[i];
            const auto &span = *inputs[i].span;
            if (!span.chain_count) continue;
            if (split || placed.references) {
                placed.chains =
                    offsets.reserve<CalendarChain>(split ? upload.split[i].chains.size() : span.chain_count);
                if (split || inputs[i].invocation < 0)
                    placed.members = offsets.reserve<CalendarChainMember>(span.member_count);
            } else {
                const auto &shared = upload.spans[placed.first_span];
                placed.chains = shared.chains;
                placed.members = shared.members;
            }
        }
    }
    header.notify_slots_count = slots;
    header.barrier_count = resources.barriers;
    header.barrier_kinds_offset = offsets.reserve<CalendarBarrierKind>(header.barrier_count);
    if (has_graph && image.completion.slot_count) {
        header.completion_ranges = offsets.reserve<CalendarCompletionRange>(inputs.size());
        header.completion_slots = image.completion.slot_count;
        header.split_chains = split;
    }
    if (has_graph) {
        header.replica_stride = lines * sizeof(CalendarDispatchLine);
        upload.replica_stride = header.replica_stride;
        if (split && outer.bindings.dispatch_stride) {
            header.outer_patches = offsets.reserve<CalendarOuterPatch>(outer_count);
            const auto slots = image.completion.slot_count;
            static_cast<CalendarBindings &>(image) = outer.bindings;
            image.completion.slot_count = slots;
            image.fixed = nullptr;
        }
    } else if (!inputs.empty()) {
        upload.replica_stride = outer.bindings.dispatch_stride;
        const auto binding_begin = offsets.reserve<CalendarDispatchLine>(
            outer.bindings.dispatch_stride / sizeof(CalendarDispatchLine) * CALENDAR_DISPATCH_REPLICAS
        );
        if (binding_begin != outer.positions.front().bindings ||
            offsets.reserve<std::byte>(outer.auxiliary.size(), CALENDAR_PREFETCH_LINE_BYTES) != outer.auxiliary_offset)
            return false;
    }
    upload.uses = offsets.reserve<CalendarCompletionUse>(header.completion_ranges ? outer.uses.size() : 0);
    uint32_t graph_fanin = image.completion.slot_count + outer.bindings.fanin_slot_count;
    for (uint32_t i = 0; i < inputs.size(); ++i) {
        const auto &span = *inputs[i].span;
        auto &placed = upload.spans[i];
        if (inputs[i].invocation >= 0) {
            placed.fanin_base = graph_fanin;
            graph_fanin += span.fanin_count;
        }
        if (placed.references) placed.slices = offsets.reserve<CalendarLaneSlice>(workers);
        else placed.slices = upload.spans[placed.first_span].slices;
        if (pmu) placed.pmu = offsets.reserve<CalendarPmuCell>(span.row_count);
    }
    if (has_graph) header.notify_slots_offset = offsets.reserve<uint64_t>(slots);
    header.boundary_arrivals_offset = offsets.reserve<uint64_t>(header.boundary_count);
    header.boundary_graphs_offset = offsets.reserve<uint32_t>(header.boundary_count);
    header.graph_order_offset = offsets.reserve<uint32_t>(outer.order.size());
    constexpr uint32_t max_bootstrap_rows = 4096;
    if (outer.boot_boundary && boot_rows <= max_bootstrap_rows)
        header.bootstrap_lane_cut = (outer.boot_boundary << 1) | uint32_t{outer.boot_finish};
    header.lanes_offset =
        offsets.reserve<CalendarLane>(workers, has_graph ? alignof(CalendarLane) : sizeof(CalendarLane));
    if (!has_graph) header.notify_slots_offset = offsets.reserve<uint64_t>(slots);
    header.span_offset = offsets.reserve<CalendarSpanRecord>(inputs.size());
    for (uint32_t w = 0; w < workers; ++w) {
        auto &lane = upload.lanes[w];
        const auto &total = totals[w];
        if (total.rows > UINT32_MAX - header.boundary_count) return false;
        lane.dispatch_replica_stride = upload.replica_stride;
        lane.flags = total.flags;
        lane.business_end = total.rows ? total.rows + total.last_span : 0;
        lane.row_count = total.rows + header.boundary_count;
        if (total.sampled || (ordinary_sampled && outer.lanes[w].rows) || (pmu && total.rows))
            lane.diagnostics_offset = 1;
        if (lane.diagnostics_offset && !has_graph)
            lane.diagnostics_offset = offsets.reserve<CalendarRowDiagnostics>(lane.row_count);
        if (lane.row_count) image.active_worker_end[w < clusters ? 0 : 1] = w + 1;
    }
    if (!offsets.valid) return false;
    header.source_bytes = offsets.size;
    if (has_graph) {
        header.dispatch_offset = offsets.reserve<CalendarDispatchLine>(lines * CALENDAR_DISPATCH_REPLICAS);
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto &placed = upload.spans[i];
            if (inputs[i].invocation < 0) placed.bindings -= header.outer_bindings;
            placed.bindings += header.dispatch_offset;
            if (inputs[i].invocation >= 0)
                placed.auxiliary = offsets.reserve<std::byte>(inputs[i].span->auxiliary_bytes, 128);
        }
        header.graph_output_end = offsets.size;
        for (auto &lane : upload.lanes) {
            lane.rows_offset = offsets.reserve<CalendarExecutionRow>(std::max(1u, lane.row_count), 128);
            if (lane.diagnostics_offset)
                lane.diagnostics_offset = offsets.reserve<CalendarRowDiagnostics>(lane.row_count, 128);
        }
        if (header.completion_slots && !calendar_prefix_stride(header.completion_slots)) return false;
        if (header.completion_slots)
            header.prefix_offset = offsets.reserve<std::byte>(
                uint64_t{calendar_prefix_stride(header.completion_slots)} * PLATFORM_MAX_AICPU_THREADS, 128
            );
    }
    if (!inputs.empty()) {
        const auto &last = *inputs.back().span;
        if (last.exit_count) {
            if (last.exit_worker >= workers) return false;
            auto &lane = upload.lanes[last.exit_worker];
            lane.exit_wait_offset = upload.spans.back().auxiliary;
            lane.exit_wait_count = last.exit_count;
        }
    }
    header.execution_bytes = offsets.size;
    return offsets.valid;
}

namespace {
bool emit_outer_bindings(
    CalendarBindings &image, const CalendarSource &source, const CalendarSpan &span, const CalendarUpload::Span &placed,
    std::byte *auxiliary
) {
    const uint32_t bindings = placed.bindings;
    const auto first_fanin = image.fanin_slot_count;
    const auto first_fusion = image.fused_fanins.size();
    if (span.fanin_count > UINT32_MAX - first_fanin) return false;
    image.fanin_slot_count += span.fanin_count;
    for (uint32_t f = 0; f < span.fusion_count; ++f) {
        auto group = source.fusions[span.first_fusion + f];
        group.slot += first_fanin;
        image.fused_fanins.push_back(group);
    }
    const uint32_t exit_offset = placed.auxiliary;
    using Kind = CalendarImage::WaitKind;
    for (uint32_t i = 0; i < span.exit_count; ++i)
        image.waits.push_back(
            {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)), Kind::COMPLETION,
             source.exits[span.first_exit + i], 0}
        );
    uint32_t emitted = 0;
    for (uint32_t t = 0; t < span.task_count; ++t) {
        const auto &task = source.tasks[span.first_task + t];
        if (task.id >= image.completion.tasks.size()) return false;
        const uint32_t global = task.id;
        const auto emit_waits = [&](uint32_t offset, bool inlined) {
            for (uint32_t i = 0; i < task.wait_count; ++i) {
                auto patch = source.waits[task.first_wait + i];
                patch.offset = offset + i * sizeof(CalendarWait);
                patch.inlined = inlined;
                patch.index += patch.kind == Kind::FANIN       ? first_fanin :
                               patch.kind == Kind::FUSED_FANIN ? first_fusion :
                                                                 0;
                image.waits.push_back(patch);
            }
        };
        const auto &role_bindings = task.bindings;
        const bool inline_wait = task.inline_wait;
        uint32_t wait_offset = 0;
        uint32_t barrier_wait = 0;
        image.completion.tasks[global] = task.counter;
        image.barrier_only_completion[global] = task.barrier_only;
        if (task.wait_count && !inline_wait) {
            wait_offset = placed.auxiliary + task.waits_offset;
            if (!wait_offset) return false;
            emit_waits(wait_offset, false);
        }
        barrier_wait = task.barrier_wait_count ? placed.auxiliary + task.barrier_wait_offset : 0;
        if (task.barrier_wait_count && !barrier_wait) return false;
        for (uint32_t i = 0; i < task.barrier_wait_count; ++i) {
            auto patch = source.waits[task.first_wait + task.wait_count + i];
            patch.offset = barrier_wait + i * sizeof(CalendarWait);
            image.waits.push_back(patch);
        }

        const CalendarExecutionExtra extra{
            global,
            task.timing_slot,
            0,
            barrier_wait,
            task.barrier_wait_count,
            task.defer_flags,
            task.has_predicate && task.rows > 1
        };
        const uint32_t extra_offset = placed.auxiliary + task.extra_offset;
        std::memcpy(auxiliary + task.extra_offset, &extra, sizeof(extra));
        image.extras.push_back({extra_offset, global});
        for (uint32_t role = 0; role < 3; ++role) {
            const uint32_t index = role_bindings[role];
            if (index == UINT32_MAX) continue;
            // Dense role indices guarantee that only the final half-line
            // of an odd span can remain unwritten after binding.
            if (index != emitted || index >= span.binding_count) return false;
            ++emitted;
            const auto offset = static_cast<uint32_t>(bindings + index * sizeof(CalendarDispatch));
            uint32_t role_wait_offset = wait_offset;
            uint32_t inline_wait_index = UINT32_MAX;
            if (inline_wait) {
                role_wait_offset = offset + offsetof(CalendarDispatch, inline_wait);
                inline_wait_index = static_cast<uint32_t>(image.waits.size());
                emit_waits(role_wait_offset, true);
            }
            image.dispatches.push_back({offset, global, role, inline_wait_index, role_wait_offset, extra_offset});
        }
    }
    return emitted == span.binding_count;
}
}  // namespace

// The immutable offsets and inline wait references are checked once, before
// the plan can be published. Dynamic addresses are bound independently.
bool CalendarBindings::valid_dispatches() const {
    const uint64_t end = dispatch_begin + uint64_t{dispatch_stride} * CALENDAR_DISPATCH_REPLICAS;
    if (end > auxiliary_end) return false;
    size_t inline_count = 0;
    for (const auto &wait : waits) {
        if (wait.inlined) ++inline_count;
        else if (wait.offset < end || uint64_t{wait.offset} + sizeof(CalendarWait) > auxiliary_end) return false;
    }
    for (const auto &patch : dispatches) {
        if (patch.offset < dispatch_begin ||
            uint64_t{patch.offset - dispatch_begin} + sizeof(CalendarDispatch) > dispatch_stride ||
            patch.extra_offset < end || uint64_t{patch.extra_offset} + sizeof(CalendarExecutionExtra) > auxiliary_end)
            return false;
        const bool inlined = patch.waits_offset == patch.offset + offsetof(CalendarDispatch, inline_wait);
        if (inlined) {
            if (!inline_count || patch.inline_wait_index >= waits.size()) return false;
            const auto &wait = waits[patch.inline_wait_index];
            if (!wait.inlined || wait.offset != patch.waits_offset) return false;
            --inline_count;
        } else if (patch.inline_wait_index != UINT32_MAX ||
                   (patch.waits_offset && (patch.waits_offset < end ||
                                           uint64_t{patch.waits_offset} + sizeof(CalendarWait) > auxiliary_end))) {
            return false;
        }
    }
    return inline_count == 0;
}

// All ordinary records share the same compact address space even if a Graph
// separates adjacent ordinary spans. Only the execution replica stride varies.
bool encode_outer_records(
    CalendarSource &source, const std::vector<CalendarSelection> &inputs, uint32_t count, uint32_t graph_count
) {
    auto records = std::make_unique<CalendarSource::OrdinaryRecords>();
    auto &bindings = records->bindings;
    bindings.completion.tasks.resize(count);
    bindings.barrier_only_completion.resize(count);
    bindings.waits.reserve(source.waits.size() + source.exits.size());
    bindings.extras.reserve(source.tasks.size());
    records->lanes.assign(source.workers, {0, 0, CALENDAR_LANE_PLAIN_CALLS, 0});
    records->boundaries.resize(inputs.empty() ? 0 : inputs.size() - 1);
    records->positions.reserve(inputs.size());
    records->span_by_rank.assign(graph_count, UINT32_MAX);
    uint64_t lines = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        records->positions.push_back({input.invocation});
        if (input.invocation >= 0) {
            const auto rank = static_cast<uint32_t>(input.invocation);
            if (rank >= graph_count || records->span_by_rank[rank] != UINT32_MAX) return false;
            records->span_by_rank[rank] = i;
            records->order.push_back(rank);
            if (!i) records->initial_graph = rank + 1;
            else {
                records->boundaries[i - 1] = rank + 1;
                if (!records->boot_boundary) records->boot_boundary = i;
            }
        } else {
            if (!input.span || input.source != &source) return false;
            lines += (uint64_t{input.span->binding_count} + 1) / 2;
        }
    }
    for (uint32_t i = 0; i < graph_count; ++i)
        if (records->span_by_rank[i] == UINT32_MAX) records->order.push_back(i);
    if (!records->boundaries.empty() && !records->boot_boundary) {
        records->boot_boundary = records->boundaries.size();
        records->boot_finish = true;
    }
    if (lines > UINT32_MAX / sizeof(CalendarDispatchLine) / CALENDAR_DISPATCH_REPLICAS) return false;
    bindings.dispatch_stride = lines * sizeof(CalendarDispatchLine);
    uint32_t next = 0;
    if (lines) {
        next = graph_count ? sizeof(CalendarHeader) : inputs.front().span->standalone_bindings;
        if (!next || next % alignof(CalendarDispatchLine)) return false;
        bindings.dispatch_begin = next;
        const uint64_t end = next + uint64_t{bindings.dispatch_stride} * CALENDAR_DISPATCH_REPLICAS;
        if (end > UINT32_MAX) return false;
        records->auxiliary_offset = end;
    }
    bindings.dispatches.reserve(lines * 2);
    CalendarOffsets aux;
    for (uint32_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].invocation >= 0) continue;
        const auto &span = *inputs[i].span;
        records->resources.add(source, span);
        auto &pos = records->positions[i];
        pos.bindings = next;
        next += ((uint64_t{span.binding_count} + 1) / 2) * sizeof(CalendarDispatchLine);
        const auto start = aux.reserve<std::byte>(span.auxiliary_bytes, CALENDAR_PREFETCH_LINE_BYTES);
        if (!aux.valid || aux.size > UINT32_MAX - records->auxiliary_offset) return false;
        pos.auxiliary = records->auxiliary_offset + start;
        for (uint32_t w = 0; w < source.workers; ++w) {
            const auto k = span.first_lane + w;
            const auto rows = source.lanes[k].count;
            if (!rows) continue;
            auto &lane = records->lanes[w];
            if (rows > UINT32_MAX - lane.rows) return false;
            lane.rows += rows;
            lane.last_span = i;
            lane.flags &= source.lane_flags[k];
        }
    }
    records->auxiliary.resize(aux.size);
    bindings.auxiliary_end = records->auxiliary_offset + aux.size;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].invocation >= 0) continue;
        const auto &span = *inputs[i].span;
        auto &pos = records->positions[i];
        const size_t first_wait = bindings.waits.size();
        CalendarUpload::Span placed{};
        placed.bindings = pos.bindings;
        placed.auxiliary = pos.auxiliary;
        if (!emit_outer_bindings(
                bindings, source, span, placed, records->auxiliary.data() + (pos.auxiliary - records->auxiliary_offset)
            ))
            return false;
        if (!graph_count) continue;
        pos.first_use = records->uses.size();
        for (size_t j = first_wait; j < bindings.waits.size(); ++j) {
            const auto &wait = bindings.waits[j];
            if (wait.kind == CalendarWaitKind::COMPLETION)
                records->uses.push_back({wait.index, wait.offset | uint32_t{wait.inlined}});
        }
        if (records->uses.size() - pos.first_use != span.use_count) return false;
    }
    bindings.completion.slot_count = records->resources.chain_count;
    if (!bindings.valid_dispatches()) return false;
    decltype(source.tasks){}.swap(source.tasks);
    decltype(source.waits){}.swap(source.waits);
    decltype(source.exits){}.swap(source.exits);
    decltype(source.fusions){}.swap(source.fusions);
    source.ordinary = std::move(records);
    return true;
}

bool write_calendar(
    const std::vector<CalendarSelection> &inputs, const GraphPlanInput &graphs, const CalendarUpload &upload,
    CalendarImage &image, const SchedulerTaskMetadata *pmu_outer_tasks
) {
    const auto &header = image.header;
    auto *dst = image.data();
    if (!dst || upload.spans.size() != inputs.size()) return false;
    const bool has_graph = graphs.invocation_count != 0;
    const uint32_t replica_stride = upload.replica_stride;
    const uint32_t workers = header.worker_count;
    const uint32_t patch_offset = header.patch_offset;
    const uint32_t completion_ranges = header.completion_ranges;
    const bool split = header.split_chains;
    const auto &outer = *upload.outer;
    if (!outer.auxiliary.empty())
        std::memcpy(dst + outer.auxiliary_offset, outer.auxiliary.data(), outer.auxiliary.size());
    if (has_graph) {
        if (header.outer_patches) {
            std::memset(dst + header.outer_patches, 0, image.completion.tasks.size() * sizeof(CalendarOuterPatch));
            for (const auto &d : outer.bindings.dispatches) {
                const uint32_t target = header.dispatch_offset + (d.offset - header.outer_bindings);
                image.store(
                    header.outer_patches + d.global_task * sizeof(CalendarOuterPatch) + d.role * sizeof(uint32_t),
                    target
                );
            }
        }
        std::memcpy(dst + header.graph_order_offset, outer.order.data(), outer.order.size() * sizeof(uint32_t));
        if (!outer.boundaries.empty()) {
            std::memcpy(
                dst + header.boundary_graphs_offset, outer.boundaries.data(), outer.boundaries.size() * sizeof(uint32_t)
            );
            std::memset(dst + header.boundary_arrivals_offset, 0, outer.boundaries.size() * sizeof(uint64_t));
        }
    }
    if (upload.uses)
        std::memcpy(dst + upload.uses, outer.uses.data(), outer.uses.size() * sizeof(CalendarCompletionUse));
    image.store(0, header);
    uint32_t barrier = header.barrier_kinds_offset;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        const auto &source = *input.source;
        const auto &span = *input.span;
        const auto &placed = upload.spans[p];
        const auto *graph =
            input.invocation < 0 ? nullptr : &graphs.templates[image.instances[input.invocation].template_index];
        const uint32_t base = placed.base;
        const uint32_t rows_offset = placed.rows;
        if (!graph && (span.binding_count & 1U)) {
            const auto padding = outer.positions[p].bindings + span.binding_count * sizeof(CalendarDispatch);
            for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r)
                std::memset(dst + padding + r * outer.bindings.dispatch_stride, 0, sizeof(CalendarDispatch));
        }
        if (placed.references) {
            std::memcpy(
                dst + placed.slices, source.lanes.data() + span.first_lane, workers * sizeof(CalendarLaneSlice)
            );
            std::memcpy(dst + placed.rows, source.rows.data() + span.first_byte, span.record_bytes);
        }
        const auto chain_count = split ? upload.split[p].chains.size() : span.chain_count;
        if (placed.chains && (split || placed.references)) {
            const auto *chains = split ? upload.split[p].chains.data() : source.chains.data() + span.first_chain;
            std::memcpy(dst + placed.chains, chains, chain_count * sizeof(CalendarChain));
            if (placed.members) {
                const auto *members =
                    split ? upload.split[p].members.data() : source.members.data() + span.first_member;
                std::memcpy(dst + placed.members, members, span.member_count * sizeof(CalendarChainMember));
            }
        }
        if (span.barrier_count) {
            const uint32_t bytes = span.barrier_count * sizeof(CalendarBarrierKind);
            std::memcpy(dst + barrier, source.barriers.data() + span.first_barrier, bytes);
            barrier += bytes;
        }
        if (graph) {
            if (placed.argument_offset > UINT64_MAX - upload.graph_argument_base) return false;
            const CalendarGraphBinding binding{
                rows_offset + span.graph_tasks,
                span.graph_waits ? rows_offset + span.graph_waits : 0,
                span.graph_wait_count,
                span.graph_exits ? rows_offset + span.graph_exits : 0,
                span.exit_count,
                placed.bindings,
                span.binding_count,
                placed.auxiliary,
                span.auxiliary_bytes,
                placed.fanin_base,
                span.fanin_count,
                span.task_count,
                graph->argument_bytes ? upload.graph_argument_base + placed.argument_offset : 0,
                graph->argument_bytes
            };
            image.store(patch_offset + input.invocation * sizeof(binding), binding);
        }
        if (split && !graph) {
            const auto &mapped = upload.split[p];
            uint32_t member = 0;
            for (uint32_t c = 0; c < mapped.chains.size(); ++c) {
                while (member < mapped.chains[c].end) {
                    const auto &entry = mapped.members[member++];
                    image.completion.tasks[base + entry.task] = {c, entry.target, entry.defer_bit};
                }
            }
        }
        if (completion_ranges) {
            const uint32_t uses = graph ? 0 : span.use_count;
            const uint32_t first_use =
                uses ? upload.uses + outer.positions[p].first_use * sizeof(CalendarCompletionUse) : 0;
            const CalendarCompletionRange range{placed.chains,  static_cast<uint32_t>(chain_count),
                                                placed.members, base,
                                                first_use,      uses,
                                                replica_stride};
            image.store(completion_ranges + p * sizeof(range), range);
        }
        const auto sample = input.sample ? image.sample_offsets[p] : 0;
        const auto pmu = placed.pmu;
        if (pmu_outer_tasks != nullptr) {
            if (pmu == 0) return false;
            std::memset(dst + pmu, 0, span.row_count * sizeof(CalendarPmuCell));
            for (uint32_t i = 0; i < span.row_count; ++i) {
                const auto row = image.load<CalendarExecutionRow>(rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto id = source.row_tasks[span.first_row + i];
                const uint32_t role = row.flags & CALENDAR_EXEC_ROLE_MASK;
                const auto kernel_id =
                    graph == nullptr ? pmu_outer_tasks[id].kernel_ids[role] : graph->tasks[id].kernel_ids[role];
                if (kernel_id == UINT16_MAX) return false;
                image.store(
                    pmu + i * sizeof(CalendarPmuCell) + offsetof(CalendarPmuCell, kernel_id),
                    static_cast<uint16_t>(kernel_id)
                );
            }
        }
        const CalendarSpanRecord record{
            placed.slices,
            placed.rows,
            span.row_count,
            has_graph ? placed.bindings : 0,
            placed.sequence,
            span.exit_worker,
            span.exit_count ? placed.auxiliary : 0,
            span.exit_count,
            sample,
            placed.pmu
        };
        image.store(header.span_offset + p * sizeof(record), record);
    }
    if (has_graph) {
        std::memcpy(dst + header.lanes_offset, upload.lanes.data(), workers * sizeof(CalendarLane));
        return true;
    }
    for (uint32_t w = 0; w < workers; ++w) {
        auto lane = upload.lanes[w];
        if (!inputs.empty()) {
            const auto &part = inputs[0].source->lanes[inputs[0].span->first_lane + w];
            const auto &placed = upload.spans[0];
            if (part.count) lane.rows_offset = placed.rows + part.first * sizeof(CalendarExecutionRow);
            for (uint32_t i = 0; lane.diagnostics_offset && i < part.count; ++i)
                image.store(
                    lane.diagnostics_offset + i * sizeof(CalendarRowDiagnostics),
                    calendar_row_diagnostics(
                        header.sample_bytes ? image.sample_offsets[0] : 0, placed.pmu, part.first + i
                    )
                );
        }
        image.store(header.lanes_offset + w * sizeof(lane), lane);
    }
    return true;
}

}  // namespace simpler::percounter
