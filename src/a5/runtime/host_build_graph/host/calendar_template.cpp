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

#include "calendar_image.h"
#include "calendar_plan.h"

namespace simpler::percounter::range_calendar_detail {

namespace {

// A worker's queue can be retired by any observer. Calendar order alone does not
// settle a deferred row, so each pair needs a path of actual waits in either direction.
void plan_exclusive_urma_rows(const CalendarPhase &phase, uint32_t clusters, RangeCalendarTemplate &layout) {
    const auto count = phase.tasks.size();
    auto &exclusive = layout.exclusive_urma_rows;
    const auto candidate = [](const auto &task) {
        return task.may_defer && !task.inline_completed && (task.active_mask & 6U) != 0;
    };
    if (std::none_of(phase.tasks.begin(), phase.tasks.end(), candidate)) return;
    exclusive.resize(count);
    std::transform(phase.tasks.begin(), phase.tasks.end(), exclusive.begin(), candidate);
    std::vector<std::vector<uint32_t>> workers(layout.worker_count - clusters);
    for (uint32_t w = clusters; w < layout.worker_count; ++w) {
        auto &list = workers[w - clusters];
        for (uint32_t i = layout.indexes[w]; i < layout.indexes[w + 1]; ++i) {
            const auto id = percounter_order_task_id(layout.rows[i].entry);
            if (candidate(phase.tasks[id])) list.push_back(id);
        }
    }

    // Bound reachability work on long phases. Workers with a single use need no graph walk.
    constexpr size_t max_sources = 256;
    auto &sources = layout.reused_urma_rows;
    sources.assign(count, false);
    for (const auto &list : workers)
        if (list.size() > 1)
            for (auto id : list)
                sources[id] = true;
    const auto shared = std::count(sources.begin(), sources.end(), true);
    if (!shared) return;
    if (static_cast<size_t>(shared) > max_sources) {
        for (size_t i = 0; i < count; ++i)
            if (sources[i]) exclusive[i] = false;
        return;
    }
    std::vector<bool> reached(count);
    for (size_t src = 0; src < count; ++src) {
        if (!sources[src]) continue;
        std::fill(reached.begin(), reached.end(), false);
        reached[src] = true;
        for (size_t v = src + 1; v < count; ++v) {
            if (phase.tasks[v].inline_completed) continue;
            const auto waits_for_source = [&](const auto &inputs) {
                return std::any_of(inputs.begin(), inputs.end(), [&](int32_t u) {
                    return reached[u];
                });
            };
            reached[v] = (layout.polls_task_fanins[v] && waits_for_source(layout.barrier_waits.task_fanins[v])) ||
                         (!layout.barrier_inputs.empty() && waits_for_source(layout.barrier_inputs[v]));
        }
        for (const auto &list : workers) {
            if (list.size() < 2) continue;
            const auto occurrences = std::count(list.begin(), list.end(), src);
            if (!occurrences) continue;
            if (occurrences > 1) exclusive[src] = false;
            for (auto other : list) {
                if (other > src && !reached[other]) exclusive[src] = exclusive[other] = false;
            }
        }
    }
}

bool plan_paced_waits(const CalendarPhase &phase, const RangeCalendarTemplate &layout, std::vector<bool> &paced) {
    paced_wait_planning_call_counter().fetch_add(1, std::memory_order_relaxed);
    const auto &waits = layout.barrier_waits;
    const size_t tasks = phase.tasks.size();
    std::vector<uint32_t> owner(tasks, UINT32_MAX), row_for_task(tasks);
    std::vector<bool> reserved_worker(layout.worker_count), point_to_point(tasks);
    paced.assign(layout.rows.size(), false);
    for (uint32_t worker = 0; worker < layout.worker_count; ++worker) {
        for (uint32_t i = layout.indexes[worker]; i < layout.indexes[worker + 1]; ++i) {
            const auto id = percounter_order_task_id(layout.rows[i].entry);
            if (id >= tasks) return false;
            const auto &task = phase.tasks[id];
            if (task.active_mask != 0 && !task.is_mix && !task.sync_start && !task.has_predicate &&
                task.block_num == 1 && task.subtask_count == 1) {
                owner[id] = worker;
                row_for_task[id] = i;
            }
        }
    }
    const auto eligible = [&](size_t task, uint32_t row) {
        return waits.row_waits[row] && waits.row_input_owners[row] == CALENDAR_NO_INPUT_OWNER &&
               !waits.summarized_fanins[task] &&
               (waits.fused_fanin_credits.empty() || waits.fused_fanin_credits[task] == 0);
    };
    const auto vector_producer = [&](uint32_t task) {
        return (phase.tasks[task].active_mask & 6U) != 0;
    };
    // Keep the original task-order choice. Only the first point-to-point wait
    // with a vector sender can use paced polling on a given receiving worker.
    for (uint32_t task = 0; task < tasks; ++task) {
        const auto worker = owner[task];
        if (worker == UINT32_MAX || reserved_worker[worker] || !eligible(task, row_for_task[task])) continue;
        const auto &inputs = waits.task_fanins[task];
        if (inputs.empty() || inputs.size() > 2 || !std::all_of(inputs.begin(), inputs.end(), [&](uint32_t pred) {
                return pred < task && !phase.tasks[pred].may_defer && owner[pred] != UINT32_MAX &&
                       owner[pred] != worker;
            }))
            continue;
        const bool has_vector = std::any_of(inputs.begin(), inputs.end(), vector_producer);
        if (!has_vector && inputs.size() != 1) continue;
        paced[row_for_task[task]] = true;
        if (has_vector) {
            reserved_worker[worker] = true;
            point_to_point[task] = true;
            for (auto pred : inputs)
                if (vector_producer(pred)) point_to_point[pred] = true;
        }
    }
    // Multi-block edges use only workers and tasks still available after the
    // point-to-point selection. Other short waits keep ordinary counter polling.
    for (uint32_t worker = 0; worker < layout.worker_count; ++worker) {
        if (reserved_worker[worker]) continue;
        for (uint32_t i = layout.indexes[worker]; i < layout.indexes[worker + 1]; ++i) {
            const auto task = percounter_order_task_id(layout.rows[i].entry);
            const auto &inputs = waits.task_fanins[task];
            if (!eligible(task, i) || point_to_point[task] || inputs.size() != 1 || inputs != phase.fanins[task])
                continue;
            const uint32_t pred = inputs.front();
            if (pred >= task || point_to_point[pred] || !vector_producer(pred)) continue;
            const auto &from = phase.tasks[pred];
            const auto &to = phase.tasks[task];
            if (!from.may_defer && to.active_mask != 0 && !to.has_predicate && !from.has_predicate &&
                (from.block_num != 1 || from.subtask_count != 1 || to.block_num != 1 || to.subtask_count != 1))
                paced[i] = true;
        }
    }
    return true;
}

// A Vector that waits for a pure Cube task must also wait for the
// blocks assigned to the Cube in its own cluster. Use the last local
// return as a lower bound before polling the shared completion word.
std::vector<uint32_t> plan_cube_progress(const CalendarPhase &phase, const RangeCalendarTemplate &layout) {
    const auto &waits = layout.barrier_waits;
    const uint32_t clusters = layout.worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    const auto &index = layout.indexes;
    std::vector<uint32_t> progress(layout.rows.size());
    std::vector<uint32_t> local(phase.tasks.size(), UINT32_MAX);
    for (uint32_t cube = 0; cube < clusters; ++cube) {
        for (uint32_t i = index[cube]; i < index[cube + 1]; ++i) {
            const auto task = percounter_order_task_id(layout.rows[i].entry);
            const auto &source = phase.tasks[task];
            // Windowed and ordinary Cube calls both publish after return.
            if (source.active_mask != 1 || source.has_predicate || source.may_defer) continue;
            local[task] = i;
        }
        const uint32_t begin = clusters + PLATFORM_AIV_CORES_PER_BLOCKDIM * cube;
        for (uint32_t i = index[begin]; i < index[begin + PLATFORM_AIV_CORES_PER_BLOCKDIM]; ++i) {
            const auto task = percounter_order_task_id(layout.rows[i].entry);
            const auto &sink = phase.tasks[task];
            const uint32_t owner = waits.row_input_owners[i];
            if (sink.active_mask != 2 || sink.is_mix || sink.has_predicate || sink.may_defer || !waits.row_waits[i] ||
                !waits.has_inline_wait(task) || layout.rows[i].local_join != CALENDAR_NO_JOIN || owner != i)
                continue;
            const uint32_t producer = local[waits.task_fanins[task].front()];
            if (producer < index[cube] || producer >= index[cube + 1]) continue;
            progress[producer] = 1;
            progress[i] = producer - index[cube] + 1;
        }
    }
    return progress;
}

// An input owner can be blocked on unrelated work on another rank.
// Retain the counter escape unless its immediately preceding call
// must complete before this consumer could start on either Vector.
uint32_t adjacent_input_release(
    const CalendarPhase &phase, const RangeCalendarTemplate &layout, uint32_t task, uint32_t worker, uint32_t row,
    uint32_t owner
) {
    const auto &waits = layout.barrier_waits;
    const auto &input = phase.tasks[task];
    const auto &indices = layout.indexes;
    const auto &rows = layout.rows;
    const auto adjacent = [&](uint32_t index, uint32_t start) {
        return index > start &&
               (layout.partial.empty() || (layout.partial[index - 1].exit < 0 && layout.partial[index].entry < 0 &&
                                           layout.partial[index].prefix < 0 && !layout.partial[index].relay_token));
    };
    if ((!layout.partial.empty() && layout.partial[row].collect_cube >= 0) || !phase.allow_cross_group_handoffs ||
        input.may_defer || !waits.has_inline_wait(task) || layout.has_entry(task) ||
        (!layout.handoffs.empty() && layout.handoffs[task] != CalendarBarrierKind::None) ||
        !adjacent(row, indices[worker]) || !adjacent(owner, indices[worker - 1]))
        return 0;
    const auto u = percounter_order_task_id(rows[owner - 1].entry);
    const auto &source = phase.tasks[u];
    if (source.may_defer || source.has_predicate || waits.task_fanins[task].front() != static_cast<int32_t>(u) ||
        (!layout.exit_barriers.empty() && layout.exit_barriers[u]))
        return 0;
    CalendarLocalJoin join{};
    join.leader_lane = 1 | CALENDAR_JOIN_RELEASE_ONLY;
    join.arrive[1] = owner - indices[worker - 1] + 1;
    join.arrive[2] = row - indices[worker] + 1;
    return calendar_inline_join(join, 2);
}

}  // namespace

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    RangeCalendarTemplate &result
) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (!calendar_detail::valid_calendar_indices(plan, workers) ||
        !plan.waits.has_dimensions(plan.rows.size(), phase.tasks.size()))
        return false;
    result.worker_count = workers;
    result.indexes = plan.indices;
    result.rows = plan.rows;
    result.joins = plan.joins;
    auto &schedule = result.barrier_schedule;
    if (!plan_calendar_barriers(phase, plan.waits.task_fanins, result, schedule)) return false;
    const auto &rows = result.rows;
    const auto &joins = result.joins;
    const auto &indices = plan.indices;
    const auto &waits = result.barrier_waits;
    if (!waits.has_dimensions(rows.size(), phase.tasks.size())) return false;
    const auto progress = plan_cube_progress(phase, result);
    result.rows_offset = image.allocate<CalendarExecutionRow>(rows.size());
    if (result.rows_offset == 0) return false;
    uint32_t joins_offset = 0;

    result.binding_indexes.resize(phase.tasks.size());
    result.plain_workers.assign(workers, true);
    result.polls_task_fanins.resize(phase.tasks.size());
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        result.binding_indexes[task].fill(UINT32_MAX);
        const auto mask = phase.tasks[task].active_mask;
        for (uint32_t role = 0; role < 3; ++role) {
            if ((mask & (1U << role)) || (mask == 0 && role == 1))
                result.binding_indexes[task][role] = result.binding_count++;
        }
    }
    std::vector<bool> paced_rows;
    if (!plan_paced_waits(phase, result, paced_rows)) return false;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t begin = indices[worker];
        const uint32_t end = indices[worker + 1];
        const uint32_t lane = calendar_detail::worker_lane(clusters, worker);
        const bool cube = lane == 0;
        uint32_t barrier_cursor = 0;
        const auto next_barrier = [&]() {
            while (barrier_cursor < schedule.size()) {
                const auto kind = schedule[barrier_cursor++];
                if (calendar_barrier_participant(kind, cube)) return kind;
            }
            return CalendarBarrierKind::None;
        };
        const auto encode_barrier = [&](bool entry, uint32_t &dispatch) {
            const auto kind = next_barrier();
            for (uint32_t tag = 1; tag <= CALENDAR_BARRIER_TAG_MASK; ++tag) {
                if (kind != calendar_decode_barrier(tag, cube, entry)) continue;
                dispatch |= tag << (entry ? 0 : CALENDAR_BARRIER_EXIT_SHIFT);
                return true;
            }
            return false;
        };
        for (uint32_t i = begin; i < end; ++i) {
            const auto &row = rows[i];
            const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            if (task >= phase.tasks.size()) return false;
            const auto &input = phase.tasks[task];
            if (input.active_mask == 0 || input.has_predicate || input.may_defer) result.plain_workers[worker] = false;
            const uint32_t role = calendar_logical_role(input.active_mask, lane);
            const uint32_t binding = result.binding_indexes[task][role];
            if (binding == UINT32_MAX || waits.task_fanins[task].size() > UINT16_MAX) return false;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            uint32_t mix_delta = 0;
            uint16_t wait_count = waits.row_waits[i] ? static_cast<uint16_t>(waits.task_fanins[task].size()) : 0;
            if (row.local_join != CALENDAR_NO_JOIN) {
                if (row.local_join >= joins.size()) return false;
                mix_delta = calendar_inline_join(joins[row.local_join], lane);
                if (mix_delta == 0) {
                    if (joins_offset == 0) joins_offset = image.append_table(joins);
                    if (joins_offset == 0) return false;
                    mix_delta = joins_offset + row.local_join * sizeof(CalendarLocalJoin) - offset;
                }
                if ((joins[row.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) != lane) wait_count = 0;
            }
            uint16_t flags = static_cast<uint16_t>(role);
            if (input.sync_start) flags |= CALENDAR_EXEC_SYNC_START;
            if (!result.exit_barriers.empty() && result.exit_barriers[task]) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            if ((!result.handoffs.empty() && calendar_handoff_receives(result.handoffs[task], lane)) ||
                result.has_entry(task))
                flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
            if (!result.partial.empty()) {
                if (result.partial[i].entry >= 0) flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
                if (result.partial[i].exit >= 0) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            }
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
                    // An ordinary owner can wait on its local Cube first. A
                    // summary helper retains the start of its assigned range.
                    if (!summary) mix_delta = progress[i];
                    flags |= CALENDAR_EXEC_INPUT_OWNER;
                } else {
                    const auto release =
                        !summary && lane == 2 ? adjacent_input_release(phase, result, task, worker, i, owner) : 0U;
                    if (release) mix_delta = release;
                    else {
                        flags |= CALENDAR_EXEC_INPUT_FOLLOWER;
                        mix_delta = owner - owner_begin + 1;
                    }
                    wait_count = 0;
                }
                image.uses_cluster_input_share = true;
            }
            const bool barrier_relay = !result.partial.empty() && result.partial[i].relay_token;
            if (barrier_relay) {
                if (mix_delta || wait_count || row.local_join != CALENDAR_NO_JOIN) return false;
                flags |= CALENDAR_EXEC_INPUT_FOLLOWER;
                mix_delta = result.partial[i].relay_token;
                image.uses_cluster_input_share = true;
            }
            if (mix_delta == 0) flags |= CALENDAR_EXEC_ZERO_MIX_DELTA;
            if (wait_count != 0 && paced_rows[i]) flags |= CALENDAR_EXEC_PACED_WAIT;
            // A cluster follower can fall back to its producer's original DONE wait.
            if (wait_count != 0 || (!cube && !barrier_relay && (flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0)) {
                result.polls_task_fanins[task] = true;
                if (waits.has_inline_wait(task)) flags |= CALENDAR_EXEC_INLINE_WAIT;
            }
            if (i != begin && calendar_row_prefetchable(flags)) {
                const auto previous_offset = offset - sizeof(CalendarExecutionRow);
                auto previous = image.load<CalendarExecutionRow>(previous_offset);
                previous.flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
                image.store(previous_offset, previous);
            }
            uint32_t dispatch = binding * sizeof(CalendarDispatch);
            if (cube && progress[i] != 0) dispatch |= CALENDAR_CUBE_PROGRESS;
            if (!result.partial.empty() && result.partial[i].prefix >= 0) {
                const auto prefix = next_barrier();
                if (!cube && prefix == CalendarBarrierKind::Vector) dispatch |= CALENDAR_VECTOR_PREFIX;
                else if (prefix != CalendarBarrierKind::Mix) return false;
                dispatch |= CALENDAR_MIX_PREFIX;
            }
            if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && !encode_barrier(true, dispatch)) return false;
            if ((flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0 && !encode_barrier(false, dispatch)) return false;
            if (!cube && !result.partial.empty() && result.partial[i].entry >= 0 && result.partial[i].prefix < 0)
                dispatch |= CALENDAR_VECTOR_LOOKAHEAD;
            if (cube && i != begin && mix_delta == 0 && wait_count == 0 &&
                (flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0) {
                const uint32_t previous_offset = offset - sizeof(CalendarExecutionRow);
                auto previous = image.load<CalendarExecutionRow>(previous_offset);
                const auto tag =
                    (previous.dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
                if ((previous.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK) == 0 &&
                    calendar_decode_barrier(tag, true, false) == CalendarBarrierKind::Mix) {
                    previous.dispatch_and_barriers |= CALENDAR_CUBE_LATE_RELEASE;
                    image.store(previous_offset, previous);
                }
            }
            if (!result.collect_mask.empty()) {
                if (cube && input.active_mask == 1 && result.collect_mask[task]) {
                    if (!(flags & CALENDAR_EXEC_INPUT_FOLLOWER)) return false;
                    mix_delta |= CALENDAR_ROW_COLLECT;
                } else if (!cube && result.partial[i].collect_cube >= 0) {
                    if (!(flags & CALENDAR_ROW_AUX)) return false;
                    mix_delta |= CALENDAR_ROW_COLLECT;
                    const auto cluster = calendar_detail::worker_cluster(clusters, worker);
                    if (lane == 1 && (result.collect_mask[task] & (1u << cluster)))
                        mix_delta |= CALENDAR_ROW_LOCAL_CUBE;
                }
            }
            image.store(
                offset, CalendarExecutionRow{
                            dispatch, mix_delta, static_cast<uint16_t>(percounter_order_block_idx(row.entry)),
                            static_cast<uint16_t>(percounter_order_block_num(row.entry)), wait_count, flags
                        }
            );
        }
        if (next_barrier() != CalendarBarrierKind::None) return false;
    }

    auto &observers = result.completion_observers;
    observers.assign(phase.tasks.size(), CompletionObserver::PhaseExit);
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        if (!result.polls_task_fanins[task]) continue;
        for (int32_t predecessor : waits.task_fanins[task]) {
            if (predecessor < 0 || static_cast<size_t>(predecessor) >= observers.size()) return false;
            observers[predecessor] = CompletionObserver::DoneWait;
        }
    }
    if (!schedule.empty()) {
        for (const auto &producers : result.barrier_inputs) {
            for (int32_t producer : producers) {
                if (observers[producer] != CompletionObserver::DoneWait)
                    observers[producer] = CompletionObserver::BarrierOnly;
            }
        }
    }
    if (phase.phase_exit_sync) {
        // An explicit phase rendezvous observes synchronous exits without a DONE counter.
        for (size_t task = 0; task < observers.size(); ++task)
            if (observers[task] == CompletionObserver::PhaseExit && !phase.tasks[task].may_defer)
                observers[task] = CompletionObserver::BarrierOnly;
    }
    plan_exclusive_urma_rows(phase, clusters, result);
    // Follower fallback waits are known only after all lanes have been encoded.
    // Bake the final classification into the reusable rows before copying the prefix.
    // A window may start at any row after an input wait. Compute its
    // bounded suffix within this worker and phase, before Graph relocation.
    for (uint32_t worker = 0; worker < workers; ++worker) {
        uint32_t following = 0;
        for (uint32_t end = indices[worker + 1]; end > indices[worker];) {
            const uint32_t i = --end;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            auto row = image.load<CalendarExecutionRow>(offset);
            if (observers[percounter_order_task_id(rows[i].entry)] == CompletionObserver::BarrierOnly)
                row.flags |= CALENDAR_EXEC_BARRIER_ONLY_COMPLETION;
            if (calendar_can_bind(row)) {
                if (!(row.flags & (CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)))
                    following = 0;
                row.flags |= CALENDAR_EXEC_WINDOW;
                row.mix_delta |= std::min(following, CALENDAR_WINDOW_SIZE - 1) << CALENDAR_WINDOW_SHIFT;
                ++following;
            } else {
                following = 0;
            }
            image.store(offset, row);
        }
    }
    return true;
}

CalendarExecutionRow PreparedOrdinaryCalendar::row(uint32_t index) const {
    CalendarExecutionRow row;
    std::memcpy(&row, prefix.data() + layout.rows_offset + index * sizeof(row), sizeof(row));
    return row;
}

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared
) {
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    if (!emit_template(image, phase, plan, clusters, prepared.layout)) return false;
    const auto &schedule = prepared.layout.barrier_schedule;
    prepared.barrier_kinds_offset = image.append_table(schedule);
    prepared.barrier_count = static_cast<uint32_t>(schedule.size());
    if (!schedule.empty() && prepared.barrier_kinds_offset == 0) return false;
    prepared.prefix = std::move(image.bytes);
    prepared.uses_cluster_input_share = image.uses_cluster_input_share;
    return true;
}

bool prepare_range_template(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedRangeTemplate &prepared
) {
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    PreparedRangeTemplate result;
    if (!emit_template(image, phase, plan, clusters, result.layout)) return false;
    result.execution_rows.resize(result.layout.rows.size());
    const size_t rows_bytes = result.execution_rows.size() * sizeof(CalendarExecutionRow);
    std::memcpy(result.execution_rows.data(), image.bytes.data() + result.layout.rows_offset, rows_bytes);
    result.has_join_table = image.bytes.size() > result.layout.rows_offset + rows_bytes;
    result.layout.rows_offset = 0;
    result.uses_cluster_input_share = image.uses_cluster_input_share;
    prepared = std::move(result);
    return true;
}

uint32_t append_range_template(RangeCalendarImage &image, const PreparedRangeTemplate &prepared) {
    // When materialized, joins immediately follow aligned rows in both images,
    // so each row's relative join delta is invariant.
    static_assert(alignof(CalendarExecutionRow) % alignof(CalendarLocalJoin) == 0);
    const uint32_t rows_offset = image.append_table(prepared.execution_rows);
    if (rows_offset == 0 || (prepared.has_join_table && image.append_table(prepared.layout.joins) == 0)) return 0;
    image.uses_cluster_input_share |= prepared.uses_cluster_input_share;
    return rows_offset;
}

}  // namespace simpler::percounter::range_calendar_detail
