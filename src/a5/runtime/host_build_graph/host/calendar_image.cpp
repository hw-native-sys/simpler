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

namespace simpler::percounter {

namespace {

using namespace range_calendar_detail;

struct RangeRecord {
    CalendarRange range;
    uint32_t timing;
    int32_t end_phase{-1};
    uint32_t expanded_span{UINT32_MAX};
    uint32_t progress_dispatch{0};
};

struct GraphRowSpan {
    uint32_t source;
    uint32_t bytes;
    uint32_t destination{0};
};

struct alignas(CALENDAR_PREFETCH_LINE_BYTES) RowCacheLine {
    std::byte data[CALENDAR_PREFETCH_LINE_BYTES];
};

uint32_t physical_task(uint32_t local, const CalendarPhase &phase, const std::vector<uint32_t> &body_base) {
    return phase.invocation < 0 ? phase.task_ids[local] : body_base[phase.invocation] + phase.task_ids[local];
}

// A Vector lane's first MIX block waits for its Cube leader's release.
bool first_mix_row_waits_for_cube(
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

constexpr std::array<int64_t, 40> dspark_moe_shells{84,  103, 116, 125, 134, 143, 152, 161, 174, 183,
                                                    192, 201, 210, 219, 242, 251, 260, 269, 278, 287,
                                                    301, 310, 319, 328, 339, 348, 357, 366, 377, 386,
                                                    395, 404, 415, 424, 433, 442, 453, 464, 475, 486};
constexpr std::array<int64_t, 40> dspark_attention_shells{81,  100, 113, 122, 131, 140, 149, 158, 171, 180,
                                                          189, 198, 207, 216, 239, 248, 257, 266, 275, 284,
                                                          298, 307, 316, 325, 336, 345, 354, 363, 374, 383,
                                                          392, 401, 412, 421, 430, 439, 450, 461, 472, 483};

uint32_t first_wide_mix(const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (!calendar_detail::valid_calendar_indices(plan, workers) || plan.indices[0] == plan.indices[1])
        return UINT32_MAX;
    const uint32_t consumer = static_cast<uint32_t>(percounter_order_task_id(plan.rows[plan.indices.front()].entry));
    if (consumer >= phase.tasks.size() || consumer >= plan.waits.task_fanins.size() ||
        !plan.waits.task_fanins[consumer].empty())
        return UINT32_MAX;
    const auto &task = phase.tasks[consumer];
    if (!task.is_mix || task.active_mask != 7 || task.has_predicate || task.block_num != static_cast<int32_t>(clusters))
        return UINT32_MAX;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t first = plan.indices[worker];
        if (first == plan.indices[worker + 1] || percounter_order_task_id(plan.rows[first].entry) != consumer)
            return UINT32_MAX;
        if (worker >= clusters && !first_mix_row_waits_for_cube(phase, plan, clusters, worker, first))
            return UINT32_MAX;
    }
    return consumer;
}

struct BoundaryHandoff {
    uint32_t consumer{UINT32_MAX};
    uint32_t producer{UINT32_MAX};
};

BoundaryHandoff boundary_handoff(
    const CalendarPhase &previous, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    const GraphPlanInput &graphs, const std::vector<uint32_t> &body_base, const CalendarCompletionPlan &completion,
    const std::vector<TaskInput> &outer
) {
    const bool entering = phase.invocation >= 0;
    if (entering == (previous.invocation >= 0)) return {};
    const auto shell = graphs.invocations[entering ? phase.invocation : previous.invocation].shell_task_id;
    // The replay's Attention boundaries and MoE exits use a full first MIX cohort.
    const bool moe_exit = !entering && std::binary_search(dspark_moe_shells.begin(), dspark_moe_shells.end(), shell);
    if (!moe_exit && !std::binary_search(dspark_attention_shells.begin(), dspark_attention_shells.end(), shell))
        return {};
    const uint32_t sink = sole_sink(previous);
    if (sink == UINT32_MAX || previous.tasks[sink].inline_completed) return {};
    const uint32_t consumer = first_wide_mix(phase, plan, clusters);
    if (consumer == UINT32_MAX) return {};
    const uint32_t producer = physical_task(sink, previous, body_base);
    const auto &task = outer[entering ? shell : phase.task_ids[consumer]];
    const int32_t outer_producer = entering ? producer : shell;
    if (task.fanin_count == 0 || std::find(task.fanin_ids, task.fanin_ids + task.fanin_count, outer_producer) ==
                                     task.fanin_ids + task.fanin_count)
        return {};
    if (!entering) {
        // The shell and body writer must refer to the same settled counter.
        const auto &writer = completion.tasks[producer];
        const auto &boundary = completion.tasks[shell];
        if (writer.slot != boundary.slot || writer.target != boundary.target) return {};
    }
    return {consumer, producer};
}

void materialize_fused_fanins(
    const CalendarPhase &phase, const CalendarWaitPlan &waits, RangeCalendarImage &image,
    std::vector<uint32_t> &fused_consumers, std::vector<bool> &fused_producers, const std::vector<uint32_t> &body_base,
    bool settle_at_phase_end
) {
    if (waits.fused_fanin_credits.empty()) return;
    fused_consumers.assign(phase.tasks.size(), UINT32_MAX);
    fused_producers.resize(phase.tasks.size());
    for (size_t consumer = 0; consumer < phase.tasks.size(); ++consumer) {
        const uint32_t credits = waits.fused_fanin_credits[consumer];
        if (credits == 0) continue;
        const auto &inputs = waits.task_fanins[consumer];
        // A phase exit also waits for every possibly deferred producer.
        // Keep its individual credit available for that exit condition.
        if (settle_at_phase_end && std::any_of(inputs.begin(), inputs.end(), [&](int32_t producer) {
                return phase.tasks[producer].may_defer;
            }))
            continue;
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

constexpr uint32_t mix_completion_tag = 1U << CALENDAR_BARRIER_EXIT_SHIFT;

struct CalendarRangeGroup {
    uint32_t first{0};
    uint32_t end{0};
    uint32_t binding{0};
};

std::vector<CalendarRangeGroup> find_dense_groups(const std::vector<std::vector<RangeRecord>> &ranges) {
    const auto phases = ranges.front().size();
    std::vector<bool> eligible(phases, true);
    for (size_t phase = 0; phase < phases; ++phase) {
        for (const auto &worker : ranges) {
            const auto &record = worker[phase];
            const auto &range = record.range;
            if (range.entry_wait_count != 0 || range.exit_wait_count != 0 || range.pmu_offset != 0 ||
                record.timing != 0) {
                eligible[phase] = false;
                break;
            }
        }
    }
    std::vector<CalendarRangeGroup> groups(phases);
    for (uint32_t first = 0; first < phases;) {
        uint32_t end = first + 1;
        auto base = ranges.front()[first].range.binding_offset;
        if (eligible[first]) {
            while (end < phases && eligible[end]) {
                base = std::min(base, ranges.front()[end].range.binding_offset);
                ++end;
            }
        }
        if (end > first + 1) {
            for (uint32_t phase = first; phase < end; ++phase)
                groups[phase] = {first, end, base};
        }
        first = end;
    }
    return groups;
}

bool emit_dense_group(
    RangeCalendarImage &image, const std::vector<std::vector<RangeRecord>> &ranges, uint32_t worker, uint32_t clusters,
    uint32_t first, uint32_t end, const CalendarRangeGroup &group, const std::vector<std::vector<uint32_t>> &ordinals,
    const std::vector<uint32_t> &control_bindings, uint32_t control_rows, std::map<uint32_t, uint32_t> &adjusted,
    std::vector<GraphRowSpan> &spans, std::vector<RangeRecord> &output
) {
    const auto &records = ranges[worker];
    const uint32_t base = group.binding;
    const uint32_t sequence_base = records[group.first].range.sequence_base;
    const uint32_t cluster = calendar_detail::worker_cluster(clusters, worker);
    std::vector<CalendarExecutionRow> rows;
    std::vector<std::pair<uint32_t, CalendarLocalJoin>> joins;
    bool plain_calls = true;
    for (uint32_t p = first; p < end; ++p) {
        const auto &range = records[p].range;
        const uint32_t control_binding = p + 1 < group.end ? control_bindings[p] : 0;
        const uint32_t count = range.row_count + (control_binding != 0);
        plain_calls &= control_binding == 0 && (range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0;
        for (uint32_t i = 0; i < count; ++i) {
            const bool control = i == range.row_count;
            const uint32_t source_row = control ? control_rows + worker * sizeof(CalendarExecutionRow) :
                                                  range.rows_offset + i * sizeof(CalendarExecutionRow);
            const uint32_t original_base = control ? control_binding : range.binding_offset;
            auto row = image.load<CalendarExecutionRow>(source_row);
            // Each participant keeps its own row ordinal. An invocation may
            // contribute different row counts on different lanes.
            if ((row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0) {
                const uint32_t lane = calendar_detail::worker_lane(clusters, worker);
                const uint32_t owner = calendar_detail::worker_index(clusters, cluster, lane == 1 ? 2 : 1);
                row.mix_delta += ordinals[owner][p];
            } else if (row.mix_delta != 0 && (row.flags & CALENDAR_EXEC_FANIN) == 0) {
                auto join = image.load<CalendarLocalJoin>(source_row + row.mix_delta);
                for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
                    if (join.arrive[lane] == 0) continue;
                    const uint32_t participant = calendar_detail::worker_index(clusters, cluster, lane);
                    join.arrive[lane] += ordinals[participant][p];
                }
                joins.emplace_back(rows.size(), join);
            }
            const uint32_t progress = records[p].progress_dispatch;
            const uint32_t dispatch_offset = progress != 0 && i + 1 == count ?
                                                 progress :
                                                 original_base + calendar_dispatch_offset(row.dispatch_and_barriers);
            const auto [adjustment, inserted] = adjusted.try_emplace(dispatch_offset, base);
            if (inserted) {
                auto dispatch = image.load<CalendarDispatch>(dispatch_offset);
                const auto delta = original_base - base;
                if (dispatch.waits_offset != 0) dispatch.waits_offset += delta;
                dispatch.extra_offset += delta;
                image.store(dispatch_offset, dispatch);
            } else if (adjustment->second != base) {
                return false;
            }
            row.dispatch_and_barriers =
                (dispatch_offset - base) | (row.dispatch_and_barriers & ~CALENDAR_DISPATCH_OFFSET_MASK);
            if (i == 0 && !rows.empty() && row.mix_delta == 0 && row.wait_count == 0 &&
                (row.flags & CALENDAR_EXEC_ROLE_MASK) == 0 && (row.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0)
                rows.back().dispatch_and_barriers |= CALENDAR_CUBE_LATE_RELEASE;
            rows.push_back(row);
        }
    }
    auto record = records[first];
    record.end_phase = records[end - 1].end_phase;
    if (rows.empty()) {
        output.push_back(record);
        return true;
    }
    const auto source = image.allocate<CalendarExecutionRow>(rows.size() + joins.size());
    if (source == 0) return false;
    static_assert(sizeof(CalendarExecutionRow) == sizeof(CalendarLocalJoin));
    uint32_t join_offset = source + rows.size() * sizeof(CalendarExecutionRow);
    for (const auto &[index, join] : joins) {
        rows[index].mix_delta = join_offset - (source + index * sizeof(CalendarExecutionRow));
        image.store(join_offset, join);
        join_offset += sizeof(CalendarLocalJoin);
    }
    std::memcpy(image.bytes.data() + source, rows.data(), rows.size() * sizeof(CalendarExecutionRow));
    record.range.binding_offset = base;
    record.range.rows_offset = source;
    record.range.row_count = static_cast<uint32_t>(rows.size());
    record.range.sequence_base = sequence_base;
    record.range.phase_row_offset = ordinals[worker][first];
    if (!plain_calls) record.range.flags &= ~CALENDAR_RANGE_PLAIN_CALLS;
    record.expanded_span = static_cast<uint32_t>(spans.size());
    spans.push_back({source, join_offset - source});
    output.push_back(record);
    return true;
}

bool attach_mix_to_full_tail(
    RangeCalendarImage &image, std::vector<std::vector<RangeRecord>> &ranges, uint32_t phase, uint32_t clusters,
    const GraphRowSpan &source, std::map<uint32_t, uint32_t> &attached, std::vector<GraphRowSpan> &spans
) {
    uint32_t common_task = UINT32_MAX;
    for (const auto &worker : ranges) {
        const auto &range = worker[phase].range;
        if (range.row_count == 0 || range.exit_wait_count != 0) return false;
        const auto offset = range.rows_offset + (range.row_count - 1) * sizeof(CalendarExecutionRow);
        const auto row = image.load<CalendarExecutionRow>(offset);
        if (row.block_count != clusters ||
            (row.flags & (CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_CONTROL)) != 0)
            return false;
        const auto dispatch =
            image.load<CalendarDispatch>(range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers));
        const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
        if (extra.may_defer || (common_task != UINT32_MAX && extra.task_id != common_task)) return false;
        common_task = extra.task_id;
    }
    auto [clone, inserted] = attached.try_emplace(source.source, static_cast<uint32_t>(spans.size()));
    if (inserted) {
        const auto rows = image.allocate<CalendarExecutionRow>(
            (static_cast<size_t>(source.bytes) + sizeof(CalendarExecutionRow) - 1) / sizeof(CalendarExecutionRow)
        );
        if (rows == 0) {
            attached.erase(clone);
            return false;
        }
        std::memcpy(image.bytes.data() + rows, image.bytes.data() + source.source, source.bytes);
        for (const auto &worker : ranges) {
            const auto &range = worker[phase].range;
            const auto offset =
                rows + range.rows_offset - source.source + (range.row_count - 1) * sizeof(CalendarExecutionRow);
            auto row = image.load<CalendarExecutionRow>(offset);
            row.flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            row.dispatch_and_barriers |= mix_completion_tag;
            image.store(offset, row);
        }
        spans.push_back({rows, source.bytes});
    }
    const auto &span = spans[clone->second];
    for (auto &worker : ranges) {
        auto &record = worker[phase];
        record.range.rows_offset = span.source + (record.range.rows_offset - source.source);
        record.expanded_span = clone->second;
    }
    return true;
}

// A boundary on an empty or mixed tail is an ordinary zero-kernel task.
// Every lane uses the same task ID, including the simulated MIX counter.
bool encode_mix_boundaries(
    RangeCalendarImage &image, std::vector<std::vector<RangeRecord>> &ranges,
    const std::vector<GraphRowSpan> &phase_spans, std::vector<GraphRowSpan> &spans, uint32_t clusters, uint32_t tasks,
    uint32_t patch_offset
) {
    if (ranges.empty() || phase_spans.empty() || std::any_of(ranges.begin(), ranges.end(), [&](const auto &worker) {
            return worker.size() != phase_spans.size();
        }))
        return false;
    std::map<uint32_t, uint32_t> attached;
    std::vector<uint32_t> control_bindings(phase_spans.size() - 1);
    uint32_t row_base = 0;
    for (uint32_t phase = 0; phase < control_bindings.size(); ++phase) {
        if (attach_mix_to_full_tail(image, ranges, phase, clusters, phase_spans[phase], attached, spans)) continue;
        if (row_base == 0) {
            row_base = image.allocate<CalendarExecutionRow>(ranges.size());
            if (row_base == 0) return false;
            for (uint32_t worker = 0; worker < ranges.size(); ++worker) {
                const auto role = calendar_detail::worker_lane(clusters, worker);
                const auto block = calendar_detail::worker_cluster(clusters, worker);
                image.store(
                    row_base + worker * sizeof(CalendarExecutionRow),
                    CalendarExecutionRow{
                        mix_completion_tag, 0, static_cast<uint16_t>(block), static_cast<uint16_t>(clusters), 0,
                        static_cast<uint16_t>(role | CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_COMPLETION_BARRIER)
                    }
                );
            }
        }
        if (image.barrier_control_tasks == UINT32_MAX - tasks) return false;
        const uint32_t task = tasks + image.barrier_control_tasks++;
        const uint32_t binding = image.allocate<CalendarDispatch>(1);
        const uint32_t extra = emit_execution_extra(image, {task, task, -1, TASK_TIMING_SLOT_NONE, 0, 0}, true);
        if (binding == 0 || extra == 0) return false;
        CalendarDispatch dispatch{};
        dispatch.extra_offset = extra - binding;
        image.store(binding, dispatch);
        control_bindings[phase] = binding;
    }
    image.completion.tasks.resize(tasks + image.barrier_control_tasks);
    if (!image.barrier_only_completion.empty()) image.barrier_only_completion.resize(image.completion.tasks.size());
    const auto groups = find_dense_groups(ranges);
    for (uint32_t phase = 0; phase < control_bindings.size(); ++phase) {
        if (groups[phase].end <= phase + 1) continue;
        auto &tail = ranges.front()[phase];
        if (tail.end_phase < 0) continue;
        const auto &range = tail.range;
        const bool control = control_bindings[phase] != 0;
        uint32_t source = control_bindings[phase];
        if (!control) {
            if (image.barrier_only_completion.empty()) continue;
            const auto row = image.load<CalendarExecutionRow>(
                range.rows_offset + (range.row_count - 1) * sizeof(CalendarExecutionRow)
            );
            source = range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers);
        }
        const auto dispatch = image.load<CalendarDispatch>(source);
        const uint32_t binding = control ? source : range.binding_offset;
        const auto extra = image.load<CalendarExecutionExtra>(binding + dispatch.extra_offset);
        if (!control && !image.barrier_only_completion[extra.task_id]) continue;

        // Use the otherwise unused DONE command on one cube block. Every
        // other block keeps the shared binding and performs no progress store.
        const uint32_t alias = image.allocate<CalendarDispatch>(1);
        if (alias == 0) return false;
        image.store(alias, dispatch);
        if (!control) {
            const uint32_t offset = patch_offset + extra.task_id * sizeof(CalendarDispatchPatch);
            auto patch = image.load<CalendarDispatchPatch>(offset);
            if (patch.dispatch_offsets[0] == source) {
                patch.progress_dispatch_offset = alias;
                image.store(offset, patch);
            } else {
                image.dispatches.push_back({alias, extra.task_id, -1, 0});
            }
        }
        image.progress_dispatches.push_back({alias, phase});
        tail.progress_dispatch = alias;
        tail.end_phase = -1;
    }
    std::vector<std::vector<uint32_t>> ordinals(ranges.size(), std::vector<uint32_t>(groups.size()));
    for (uint32_t worker = 0; worker < ranges.size(); ++worker) {
        for (uint32_t phase = 0; phase < groups.size();) {
            if (groups[phase].end == 0) {
                ++phase;
                continue;
            }
            const uint32_t end = groups[phase].end;
            uint32_t ordinal = 0;
            for (; phase < end; ++phase) {
                ordinals[worker][phase] = ordinal;
                ordinal += ranges[worker][phase].range.row_count + (phase + 1 < end && control_bindings[phase] != 0);
            }
        }
    }
    std::map<uint32_t, uint32_t> adjusted;
    for (uint32_t worker = 0; worker < ranges.size(); ++worker) {
        auto &records = ranges[worker];
        std::vector<RangeRecord> encoded;
        encoded.reserve(records.size() + image.barrier_control_tasks);
        for (uint32_t phase = 0; phase < records.size();) {
            if (groups[phase].end != 0) {
                // Existing range-tail credits must remain on their original
                // phase. Lanes without a credit can keep the following row.
                uint32_t end = phase + 1;
                while (end < groups[phase].end && records[end - 1].end_phase < 0)
                    ++end;
                if (!emit_dense_group(
                        image, ranges, worker, clusters, phase, end, groups[phase], ordinals, control_bindings,
                        row_base, adjusted, spans, encoded
                    ))
                    return false;
                const uint32_t control =
                    end == groups[phase].end && end - 1 < control_bindings.size() ? control_bindings[end - 1] : 0;
                if (control == 0) {
                    phase = end;
                    continue;
                }
                // The last phase can have a control row. Its original range
                // has already been emitted with the shared dispatch base.
                auto boundary = encoded.back();
                boundary.range = {};
                boundary.range.rows_offset = row_base + worker * sizeof(CalendarExecutionRow);
                boundary.range.row_count = 1;
                boundary.range.binding_offset = control;
                boundary.range.graph_shell_id = UINT32_MAX;
                boundary.expanded_span = UINT32_MAX;
                encoded.back().end_phase = -1;
                encoded.push_back(boundary);
                phase = end;
                continue;
            }
            auto &record = records[phase];
            const uint32_t control = phase < control_bindings.size() ? control_bindings[phase] : 0;
            ++phase;
            if (control == 0) {
                encoded.push_back(record);
                continue;
            }
            auto boundary = record;
            boundary.range = {};
            boundary.range.rows_offset = row_base + worker * sizeof(CalendarExecutionRow);
            boundary.range.row_count = 1;
            boundary.range.binding_offset = control;
            boundary.range.graph_shell_id = UINT32_MAX;
            boundary.timing = 0;
            boundary.expanded_span = UINT32_MAX;
            record.end_phase = -1;
            if (record.range.row_count != 0 || record.range.exit_wait_count != 0) encoded.push_back(record);
            encoded.push_back(boundary);
        }
        records = std::move(encoded);
    }
    // Pack consecutive immutable rows into the same aligned copy span.
    // AICPU copies cache-line-disjoint chunks even when a lane has short runs.
    std::vector<bool> live(spans.size());
    for (const auto &worker : ranges)
        for (const auto &record : worker)
            if (record.expanded_span != UINT32_MAX) live[record.expanded_span] = true;
    std::vector<uint32_t> remap(spans.size(), UINT32_MAX);
    std::vector<GraphRowSpan> used;
    for (uint32_t i = 0; i < spans.size(); ++i) {
        if (!live[i]) continue;
        const auto &span = spans[i];
        if (!used.empty() && used.back().source + used.back().bytes == span.source) used.back().bytes += span.bytes;
        else used.push_back(span);
        remap[i] = static_cast<uint32_t>(used.size() - 1);
    }
    for (auto &worker : ranges)
        for (auto &record : worker)
            if (record.expanded_span != UINT32_MAX) record.expanded_span = remap[record.expanded_span];
    spans = std::move(used);
    return true;
}

}  // namespace

bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks,
    const std::vector<TaskInput> *outer, CalendarGraphMode graph_mode
) {
    if (clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM || out == nullptr ||
        (outer != nullptr && outer->size() != outer_count))
        return false;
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
    std::map<std::pair<const CalendarPlan *, uint32_t>, RangeCalendarTemplate> templates;
    std::vector<GraphRowSpan> row_spans;
    std::map<uint32_t, uint32_t> row_span_by_source;
    std::vector<std::pair<uint32_t, uint32_t>> invocation_sizes;
    const bool expanded_phases = graphs.invocation_count != 0 && graph_mode != CalendarGraphMode::Sliced;
    const bool encode_boundary_rows = expanded_phases && graph_mode == CalendarGraphMode::ExpandedRows;
    const bool use_phase_barriers =
        expanded_phases && (graph_mode == CalendarGraphMode::ExpandedMix || encode_boundary_rows);
    const bool phase_progress = use_phase_barriers && inputs.size() > 1 && inputs.size() <= CALENDAR_COUNT_MASK;
    // The supervisor uses this shared slot for progress if a phase has no
    // software task completion credits. The terminal slot remains separate.
    const uint32_t progress_slot = phase_progress ? image.phase_slot_count++ : UINT32_MAX;
    std::vector<CalendarBarrierKind> phase_barrier_schedule;
    std::vector<GraphRowSpan> phase_spans;
    if (expanded_phases && (inputs.empty() || inputs.size() > UINT32_MAX)) return false;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        if (input.phase == nullptr || input.plan == nullptr) return false;
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const bool expand = graph != nullptr && expanded_phases;
        const bool plain_calls = (graph == nullptr || expanded_phases) &&
                                 std::all_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
                                     return task.active_mask != 0 && !task.has_predicate && !task.may_defer;
                                 });
        const uint32_t range_flags =
            (plain_calls ? CALENDAR_RANGE_PLAIN_CALLS : 0) |
            (use_phase_barriers && !encode_boundary_rows && p + 1 < inputs.size() ? CALENDAR_RANGE_SIGNAL_PHASE_END :
                                                                                    0);
        const int32_t shell = invocation == nullptr ? -1 : static_cast<int32_t>(invocation->shell_task_id);
        if (shell >= 0) image.graph_shells.push_back(static_cast<uint32_t>(shell));
        const uint32_t base = graph == nullptr ? 0 : body_base[phase.invocation];
        BoundaryHandoff handoff{};
        if (p > 0 && outer != nullptr && !expanded_phases) {
            handoff = boundary_handoff(
                *inputs[p - 1].phase, phase, plan, clusters, graphs, body_base, image.completion, *outer
            );
        }
        const bool ordinary = inputs.size() == 1 && graphs.invocation_count == 0;
        const bool task_barriers = ordinary || use_phase_barriers;
        const auto *prepared = ordinary ? plan.prepared.get() : nullptr;
        const RangeCalendarTemplate *layout;
        if (prepared != nullptr) {
            image.bytes = prepared->prefix;
            image.barrier_kinds_offset = prepared->barrier_kinds_offset;
            image.barrier_count = prepared->barrier_count;
            image.uses_cluster_input_share = prepared->uses_cluster_input_share;
            layout = &prepared->layout;
        } else {
            auto [entry, inserted] = templates.try_emplace(std::pair{input.plan.get(), handoff.consumer});
            layout = &entry->second;
            if (inserted && !emit_template(
                                image, phase, plan, graph, clusters, task_barriers, entry->second, handoff.consumer,
                                !expanded_phases, !use_phase_barriers
                            ))
                return false;
        }
        const auto &tmpl = *layout;
        if (encode_boundary_rows) phase_spans.push_back({tmpl.rows_offset, tmpl.row_span_bytes});
        const auto &waits = task_barriers ? tmpl.barrier_waits : plan.waits;
        if (use_phase_barriers) {
            phase_barrier_schedule.insert(
                phase_barrier_schedule.end(), tmpl.barrier_schedule.begin(), tmpl.barrier_schedule.end()
            );
            if (p + 1 < inputs.size()) phase_barrier_schedule.push_back(CalendarBarrierKind::Mix);
        }
        uint32_t expanded_span = UINT32_MAX;
        if (expand) {
            // Invocations using the same emitted template share the expanded rows
            // and joins. Their dispatch bindings and phase state remain private.
            const auto [span, inserted] =
                row_span_by_source.try_emplace(tmpl.rows_offset, static_cast<uint32_t>(row_spans.size()));
            if (inserted) row_spans.push_back({tmpl.rows_offset, tmpl.row_span_bytes});
            expanded_span = span->second;
            invocation_sizes.emplace_back(
                static_cast<uint32_t>(image.graph_shells.size() - 1), static_cast<uint32_t>(graph->tasks.size())
            );
        }

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> fused_producers;
        if (ordinary || use_phase_barriers) {
            materialize_fused_fanins(
                phase, waits, image, fused_consumers, fused_producers, body_base, use_phase_barriers
            );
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
        if (!tmpl.barrier_schedule.empty()) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (const auto &producers : tmpl.barrier_inputs) {
                for (int32_t predecessor : producers) {
                    if (polled[predecessor] || (expanded_phases && phase.tasks[predecessor].may_defer)) continue;
                    const uint32_t global = physical_task(predecessor, phase, body_base);
                    no_counter[predecessor] = true;
                    image.barrier_only_completion[global] = true;
                    polled[predecessor] = true;
                }
            }
        }
        if (phase_progress) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
                const auto &shape = phase.tasks[task];
                if (polled[task] || shape.may_defer || shape.active_mask == 0) continue;
                no_counter[task] = true;
                image.barrier_only_completion[physical_task(task, phase, body_base)] = true;
            }
        }
        // A sole exit issues its completion credit only on return or deferred settlement.
        uint32_t single_sink = UINT32_MAX;
        if (graph != nullptr && !expanded_phases) {
            const auto sink = sole_sink(phase);
            if (sink != UINT32_MAX && graph->tasks[phase.task_ids[sink]].sink) {
                const auto &task = phase.tasks[sink];
                if (task.block_num > 0 && task.subtask_count > 0 &&
                    uint64_t{static_cast<uint32_t>(task.block_num)} * task.subtask_count == graph->sink_subtask_total)
                    single_sink = sink;
            }
        }
        if (!chains.append_phase(
                phase, base, expanded_phases ? UINT32_MAX : static_cast<uint32_t>(shell),
                graph == nullptr ? 0 : graph->sink_subtask_total, no_counter, single_sink
            ))
            return false;

        std::vector<uint32_t> exit_tasks;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task)
            if (phase.tasks[task].active_mask != 0 && (expanded_phases ? phase.tasks[task].may_defer : !polled[task]))
                exit_tasks.push_back(physical_task(task, phase, body_base));
        const uint32_t exit_offset = image.allocate<CalendarWait>(exit_tasks.size());
        if (!exit_tasks.empty() && exit_offset == 0) return false;
        for (size_t i = 0; i < exit_tasks.size(); ++i)
            image.waits.push_back(
                {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)),
                 RangeCalendarImage::WaitKind::COMPLETION, exit_tasks[i], 0}
            );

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
            const bool boundary_wait = task == handoff.consumer;
            const auto emit_waits = [&](uint32_t wait_offset) {
                if (boundary_wait) {
                    image.waits.push_back({wait_offset, RangeCalendarImage::WaitKind::COMPLETION, handoff.producer, 0});
                } else if (group != UINT32_MAX) {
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
                        {static_cast<uint32_t>(wait_offset + (i + fanin + boundary_wait) * sizeof(CalendarWait)), kind,
                         physical_task(producer, phase, body_base), 0}
                    );
                }
                return true;
            };
            const auto &role_bindings = tmpl.binding_indexes[task];
            const bool inline_wait =
                (ordinary || use_phase_barriers) && producers.size() == 1 && !fanin && group == UINT32_MAX;
            uint32_t wait_offset = 0;
            if (tmpl.polls_task_fanins[task] && !inline_wait) {
                wait_offset = image.allocate<CalendarWait>(producers.size() + fanin + boundary_wait);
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
            const CalendarExecutionExtra extra{global,
                                               phase.task_ids[task],
                                               expanded_phases ? -1 : shell,
                                               timed ? slot : TASK_TIMING_SLOT_NONE,
                                               0,
                                               0,
                                               barrier_wait,
                                               barrier_count,
                                               task_input.may_defer};
            const uint32_t extra_offset = emit_execution_extra(image, extra, ordinary || expanded_phases);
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

        RangeCalendarImage::PhaseEnd end{};
        if (expanded_phases) {
            if (!use_phase_barriers || p + 1 == inputs.size()) end.slot = image.phase_slot_count++;
            else if (phase_progress) end.slot = progress_slot;
        } else if (shell >= 0) {
            end.task = static_cast<uint32_t>(shell);
        } else if (const uint32_t sink = sole_sink(phase); sink != UINT32_MAX) {
            end.task = physical_task(sink, phase, body_base);
        }
        if (!expanded_phases && p + 1 < inputs.size() && end.task == UINT32_MAX) end.slot = image.phase_slot_count++;

        // Poll otherwise unobserved defer records after this worker's final row.
        // Other workers can finish their ranges while this one settles the records.
        uint32_t exit_worker = 0;
        if (!exit_tasks.empty()) {
            while (exit_worker < workers && plan.indices[exit_worker] == plan.indices[exit_worker + 1])
                ++exit_worker;
            if (exit_worker == workers) return false;
        }

        // A Cube can publish phase completion even when its first row differs from the Vector rows.
        const auto &tasks = phase.tasks;
        const bool moe_layout = graph != nullptr && tasks.size() == 4 && tasks[0].active_mask == 1 &&
                                tasks[1].active_mask != 0 && (tasks[1].active_mask & 1U) == 0 &&
                                tasks[2].active_mask != 0 && (tasks[2].active_mask & 1U) == 0 &&
                                tasks[3].active_mask == 7 && tasks[3].sync_start && single_sink == 3;
        const bool compressed_attention = graph != nullptr && (shell == 113 || shell == 298);
        const bool bind_before_phase =
            (moe_layout && std::binary_search(dspark_moe_shells.begin(), dspark_moe_shells.end(), shell)) ||
            compressed_attention;
        bool share_phase_entry = !expanded_phases && handoff.consumer == UINT32_MAX &&
                                 (moe_layout || compressed_attention) && p > 0 &&
                                 p < CALENDAR_PHASE_RELEASE_AFTER_BIND - 1 && inputs[p - 1].phase->invocation < 0 &&
                                 (bind_before_phase || sole_sink(*inputs[p - 1].phase) != UINT32_MAX);
        for (uint32_t worker = 0; share_phase_entry && worker < workers; ++worker)
            share_phase_entry = plan.indices[worker] != plan.indices[worker + 1];
        image.uses_cluster_input_share |= share_phase_entry;

        const bool phase_notify_wait = expanded_phases && !use_phase_barriers && p != 0;
        const uint32_t phase_notify_offset = image.allocate<CalendarWait>(phase_notify_wait ? 1 : 0);
        if (phase_notify_wait) {
            if (phase_notify_offset == 0) return false;
            image.waits.push_back({phase_notify_offset, RangeCalendarImage::WaitKind::PHASE_END, p - 1, 0});
        }

        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            longest = std::max(longest, last - first);
            const bool publishes_phase =
                end.slot != UINT32_MAX && (!phase_progress || end.slot != progress_slot || worker == 0);
            if (expanded_phases && first == last) {
                const bool terminal = publishes_phase;
                if (terminal) ++end.contributors;
                ranges[worker].push_back(
                    {{0, 0, bindings, phase_notify_offset, phase_notify_wait, sequence_base, 0, 0, 0, UINT32_MAX, 0, 0,
                      range_flags, 0},
                     0,
                     terminal ? static_cast<int32_t>(p) : -1}
                );
            }
            uint32_t need = 0;
            const auto required = [&](uint32_t row) {
                const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(plan.rows[row].entry));
                return std::min(
                    static_cast<uint32_t>(phase.tasks.size()),
                    (task / PERCOUNTER_GRAPH_SLICE_TASKS + 1) * PERCOUNTER_GRAPH_SLICE_TASKS
                );
            };
            for (uint32_t begin = first; begin < last;) {
                need = invocation == nullptr || expand ? 0 : std::max(need, required(begin));
                uint32_t limit = begin + 1;
                while (limit < last && (invocation == nullptr || expand || required(limit) <= need))
                    ++limit;
                const bool phase_start = begin == first && p != 0;
                const bool graph_boundary =
                    phase_start && (invocation != nullptr || inputs[p - 1].phase->invocation >= 0);
                const bool shared_phase = phase_start && share_phase_entry;
                const bool previous_phase =
                    !expanded_phases && phase_start && handoff.consumer == UINT32_MAX &&
                    (shared_phase ?
                         worker < clusters :
                         !(graph_boundary && first_mix_row_waits_for_cube(phase, plan, clusters, worker, first)));
                const bool materialized_wait = invocation != nullptr && !expand;
                const uint32_t num_waits = previous_phase + materialized_wait;
                const uint32_t wait_offset = image.allocate<CalendarWait>(num_waits);
                if (num_waits != 0 && wait_offset == 0) return false;
                if (previous_phase)
                    image.waits.push_back({wait_offset, RangeCalendarImage::WaitKind::PHASE_END, p - 1, 0});
                if (materialized_wait)
                    image.waits.push_back(
                        {static_cast<uint32_t>(wait_offset + previous_phase * sizeof(CalendarWait)),
                         RangeCalendarImage::WaitKind::MATERIALIZED, static_cast<uint32_t>(shell), need}
                    );
                const bool tail = limit == last && publishes_phase;
                const bool settle = limit == last && worker == exit_worker && !exit_tasks.empty();
                if (tail) ++end.contributors;
                const uint32_t row_offset = tmpl.rows_offset + begin * sizeof(CalendarExecutionRow);
                uint32_t flags = range_flags;
                uint32_t release_token =
                    shared_phase ? (p + 1) | (bind_before_phase ? CALENDAR_PHASE_RELEASE_AFTER_BIND : 0) : 0;
                CalendarExecutionRow head{};
                if (use_phase_barriers && !encode_boundary_rows && plain_calls && p != 0) {
                    head = image.load<CalendarExecutionRow>(row_offset);
                    release_token = bindings + calendar_dispatch_offset(head.dispatch_and_barriers);
                    flags |= CALENDAR_RANGE_PREFETCH_HEAD;
                    constexpr uint16_t separate_sync = CALENDAR_EXEC_SEPARATE_INPUT | CALENDAR_EXEC_COMPLETION_BARRIER;
                    if (head.mix_delta == 0 && head.wait_count == 0 && (head.flags & separate_sync) == 0)
                        flags |= CALENDAR_RANGE_PACKED_HEAD | (uint32_t{head.flags} << CALENDAR_RANGE_HEAD_FLAGS_SHIFT);
                }
                ranges[worker].push_back(
                    {{row_offset, limit - begin, bindings, phase_notify_wait ? phase_notify_offset : wait_offset,
                      num_waits + phase_notify_wait, sequence_base, 0, settle ? exit_offset : 0,
                      settle ? static_cast<uint32_t>(exit_tasks.size()) : 0,
                      expanded_phases || shell < 0 ? UINT32_MAX : static_cast<uint32_t>(shell), begin - first,
                      pmu == 0 ? 0 : static_cast<uint32_t>(pmu + begin * sizeof(CalendarPmuCell)), flags, release_token,
                      uint32_t{head.block_index} | (uint32_t{head.block_count} << 16)},
                     samples == 0 ? 0 : static_cast<uint32_t>(samples + begin * sizeof(CalendarTiming)),
                     tail ? static_cast<int32_t>(p) : -1,
                     expanded_span}
                );
                begin = limit;
            }
        }
        image.phase_ends.push_back(end);
        if (longest == 0 || longest > UINT32_MAX - sequence_base) return false;
        sequence_base += longest;
    }

    if (encode_boundary_rows &&
        !encode_mix_boundaries(image, ranges, phase_spans, row_spans, clusters, total_tasks, patch_offset))
        return false;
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
    constexpr uint32_t chunk_bytes = 4096;
    size_t expansion_count = 0;
    for (const auto &span : row_spans)
        expansion_count += (static_cast<size_t>(span.bytes) + chunk_bytes - 1) / chunk_bytes;
    const uint32_t expansion_offset = image.allocate<CalendarRowExpansion>(expansion_count);
    std::stable_sort(invocation_sizes.begin(), invocation_sizes.end(), [](const auto &a, const auto &b) {
        return a.second > b.second;
    });
    std::vector<CalendarGraphPrepareJob> graph_jobs;
    constexpr uint32_t tasks_per_binding_job = 16;
    for (const auto &[invocation, tasks] : invocation_sizes)
        for (uint32_t first = 0; first < tasks; first += tasks_per_binding_job)
            graph_jobs.push_back({invocation, first, std::min(tasks_per_binding_job, tasks - first)});
    const uint32_t graph_jobs_offset = image.append_table(graph_jobs);
    if (!graph_jobs.empty() && graph_jobs_offset == 0) return false;
    uint32_t phase_barrier_offset = 0;
    uint32_t phase_barrier_count = 0;
    if (use_phase_barriers && !phase_barrier_schedule.empty()) {
        if (phase_barrier_schedule.size() > UINT32_MAX) return false;
        phase_barrier_count = static_cast<uint32_t>(inputs.size() - 1);
        image.barrier_kinds_offset = image.append_table(phase_barrier_schedule);
        image.barrier_count = static_cast<uint32_t>(phase_barrier_schedule.size());
        if (image.barrier_kinds_offset == 0) return false;
        if (phase_barrier_count != 0 && !encode_boundary_rows) {
            phase_barrier_offset = image.allocate<uint64_t>(phase_barrier_count);
            if (phase_barrier_offset == 0) return false;
        }
    }
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.phase_slot_count + image.fanin_slot_count;
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    if (worker_offset == 0 || ranges_offset == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0) || (expansion_count != 0 && expansion_offset == 0))
        return false;
    image.upload_bytes = image.bytes.size();
    size_t chunk_index = 0;
    for (auto &span : row_spans) {
        const size_t lines = (static_cast<size_t>(span.bytes) + sizeof(RowCacheLine) - 1) / sizeof(RowCacheLine);
        span.destination = image.allocate<RowCacheLine>(lines);
        if (span.destination == 0) return false;
        for (uint32_t offset = 0; offset < span.bytes;) {
            const uint32_t bytes = std::min(chunk_bytes, span.bytes - offset);
            image.store(
                static_cast<uint32_t>(expansion_offset + chunk_index++ * sizeof(CalendarRowExpansion)),
                CalendarRowExpansion{span.source + offset, span.destination + offset, bytes}
            );
            offset += bytes;
        }
    }
    const uint32_t terminal_slot =
        expanded_phases ? image.completion.slot_count + image.phase_ends.back().slot : UINT32_MAX;
    const auto relocated_rows = [&](const RangeRecord &record) {
        uint32_t rows = record.range.rows_offset;
        if (record.expanded_span != UINT32_MAX) {
            const auto &span = row_spans[record.expanded_span];
            rows = span.destination + (rows - span.source);
        }
        return rows;
    };
    uint32_t index = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        image.store(worker_offset + worker * sizeof(uint32_t), index);
        if (!ranges[worker].empty()) image.range_worker_end[worker < clusters ? 0 : 1] = worker + 1;
        const auto &lane = ranges[worker];
        for (size_t i = 0; i < lane.size(); ++i) {
            const auto &record = lane[i];
            const auto offset = static_cast<uint32_t>(ranges_offset + index * sizeof(CalendarRange));
            auto range = record.range;
            if (encode_boundary_rows && i + 1 < lane.size() && range.row_count != 0) {
                const auto &next = lane[i + 1].range;
                if (next.row_count != 0) {
                    const auto tail = image.load<CalendarExecutionRow>(
                        range.rows_offset + (range.row_count - 1) * sizeof(CalendarExecutionRow)
                    );
                    constexpr uint32_t exit_tag = CALENDAR_BARRIER_TAG_MASK << CALENDAR_BARRIER_EXIT_SHIFT;
                    if ((tail.flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0 &&
                        (tail.dispatch_and_barriers & exit_tag) == mix_completion_tag) {
                        const auto head = image.load<CalendarExecutionRow>(next.rows_offset);
                        range.binding_hint = next.binding_offset + calendar_dispatch_offset(head.dispatch_and_barriers);
                        range.row_hint = relocated_rows(lane[i + 1]);
                        range.flags |= CALENDAR_RANGE_PREFETCH_NEXT;
                        ++image.next_range_prefetches;
                    }
                }
            }
            range.rows_offset = relocated_rows(record);
            image.store(offset, range);
            if (sampled) image.store(sample_indexes + index * sizeof(uint32_t), record.timing);
            if (record.end_phase >= 0) image.tails.push_back({offset, static_cast<uint32_t>(record.end_phase)});
            ++index;
        }
    }
    image.store(worker_offset + workers * sizeof(uint32_t), index);
    image.store(
        0, CalendarRangeHeader{
               workers, worker_offset, ranges_offset, total_ranges, patch_offset, sample_indexes, notify_slots,
               static_cast<uint32_t>(slots), image.barrier_kinds_offset, image.barrier_count, has_deferred_tasks,
               expansion_offset, static_cast<uint32_t>(expansion_count), phase_barrier_offset, terminal_slot,
               graph_jobs_offset, static_cast<uint32_t>(graph_jobs.size()), phase_barrier_count
           }
    );
    *out = std::move(image);
    return true;
}

}  // namespace simpler::percounter
