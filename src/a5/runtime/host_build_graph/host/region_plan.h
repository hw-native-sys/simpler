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
/**
 * Host-side planning for the percounter scheduler: the layout of its GM region
 * and the tables inside it.
 *
 * Host-only (it uses the STL). Everything here is `inline` and free-standing so
 * it can be unit-tested without a Runtime.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "calendar_planning_stats.h"
#include "common/device_phase.h"
#include "host/scheduler_notification_address.h"
#include "host_build_graph/graph.h"
#include "host_build_graph/host/calendar_contract.h"
#include "host_build_graph/host/control_folding.h"
#include "host_build_graph/runtime_types.h"
#include "scheduler/wire_types.h"
#include "scheduler/profiling_types.h"
#include "scheduler/scheduler_types.h"

namespace simpler::percounter {

/** Host-side plan of the uploaded metadata and the device scratch. */
struct PercounterLayout {
    uint64_t total_size;
    uint64_t task_count;
    uint64_t table_task_count;
    uint64_t control_offset;
    uint64_t sinks_offset;
    uint64_t counters_offset;
    uint64_t async_groups_offset;
    uint64_t async_entries_offset;
    uint64_t async_completions_offset;
    uint64_t async_completion_capacity;
    uint64_t mix_task_count;
    bool requires_mix_init;
    uint64_t graph_invocation_count;
    uint64_t graph_invocations_offset;
    uint64_t graph_prepare_offset;
    uint64_t graph_templates_offset;
    uint64_t graph_templates_bytes;
    uint64_t upload_size;
    uint64_t task_timing_offset;
    uint32_t task_timing_workers;
    uint32_t profiling_level;
    // Host-read offsets are relative to the run's profiling allocation.
    uint64_t profiling_bytes;
    uint64_t profiling_upload_bytes;
    uint64_t profile_buffers_offset;
    uint64_t aicpu_profile_offset;
    uint64_t graph_profiles_offset;
    uint64_t task_records_offset;
    uint64_t task_record_stride;
    uint64_t scalar_records_offset;
    uint64_t event_records_offset;
    uint32_t task_record_capacity;
    uint32_t event_record_capacity;
};

struct GraphLayoutInput {
    uint64_t body_task_count{0};
    uint64_t invocation_count{0};
    uint64_t templates_bytes{0};
};

struct HostBodyTask {
    uint32_t subtask_total;
    uint32_t active_mask;
    uint32_t block_num;
    bool sync_start;
    bool sink;
    bool has_predicate;
    std::array<int32_t, PLATFORM_CORES_PER_BLOCKDIM> kernel_ids{};
    int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    int32_t tensor_count{};
    int32_t scalar_count{};
    bool may_defer{false};
    bool phase_anchor{false};
};

struct HostGraphTemplate {
    std::vector<HostBodyTask> tasks;
    uint32_t entry_count{0};  // One address per active role, independent of the block count.
    uint64_t template_offset{0};
    std::vector<int32_t> fanin_offsets;
    std::vector<int32_t> fanin_indices;
    uint64_t executable_blocks{0};
    uint64_t execution_rows{};
    uint64_t mix_task_count{0};
    uint64_t defer_rows{0};
    uint64_t argument_bytes{};
    simpler::hbg::CalendarContract contract;
};

struct GraphInvocationInput {
    int64_t shell_task_id;
    uint32_t template_index;
};

struct GraphInstanceLayout {
    uint32_t shell_task_id;
    uint32_t template_index;
    uint32_t body_base;
    uint32_t task_count;
};

struct GraphPlanInput {
    const HostGraphTemplate *templates{nullptr};
    size_t template_count{0};
    const GraphInvocationInput *invocations{nullptr};
    size_t invocation_count{0};
};

struct ExternalAddresses {
    uint64_t graph_storage{0};
    uint64_t graph_storage_count{0};
};

inline bool plan_layout(
    uint64_t table_task_count, uint64_t block_total, PercounterLayout *layout, uint32_t cluster_count,
    uint64_t mix_task_count = 0, const GraphLayoutInput &graph = {}, uint64_t defer_rows = 0,
    uint32_t profiling_level = 0, bool uses_cluster_input_share = false, uint32_t task_timing_workers = 0,
    uint32_t boundary_count = 0
) {
    if (layout == nullptr || cluster_count == 0 || cluster_count > SCHEDULER_CLUSTER_CAPACITY ||
        task_timing_workers > SCHEDULER_WORKER_CAPACITY || graph.body_task_count > UINT32_MAX ||
        table_task_count > UINT32_MAX - graph.body_task_count)
        return false;
    const uint64_t task_count = table_task_count + graph.body_task_count;
    if (graph.invocation_count > table_task_count || mix_task_count > task_count) return false;

    PercounterLayout next{};
    next.profiling_level = profiling_level;
    next.task_timing_workers = task_timing_workers;
    next.task_record_capacity = static_cast<uint32_t>(std::min(block_total, uint64_t{65536}));
    if (profiling_level >= 2) {
        constexpr uint32_t events_per_block = 12;
        const uint64_t event_capacity =
            uint64_t{std::min(next.task_record_capacity, 2048U)} * events_per_block + uint64_t{boundary_count} * 3;
        if (event_capacity > UINT32_MAX) return false;
        next.event_record_capacity = static_cast<uint32_t>(event_capacity);
    }
    next.task_count = task_count;
    next.table_task_count = table_task_count;
    next.mix_task_count = mix_task_count;
    next.requires_mix_init = mix_task_count != 0 || uses_cluster_input_share;
    next.graph_invocation_count = graph.invocation_count;
    next.graph_templates_bytes = graph.templates_bytes;
    next.async_completion_capacity = defer_rows;

    uint64_t cursor = 0;
    const auto reserve = [&](uint64_t count, uint64_t size, uint64_t alignment, uint64_t &offset) {
        uint64_t bytes;
        return scheduler_layout_checked_mul(count, size, &bytes) &&
               scheduler_layout_reserve(&cursor, bytes, alignment, &offset);
    };
#define PERCOUNTER_RESERVE(count, type, field) reserve((count), sizeof(type), alignof(type), next.field)
    if (!PERCOUNTER_RESERVE(1, PercounterControl, control_offset) ||
        !PERCOUNTER_RESERVE(graph.invocation_count == 0 ? table_task_count : 0, uint64_t, sinks_offset) ||
        (graph.invocation_count != 0 &&
         (!PERCOUNTER_RESERVE(graph.invocation_count, PercounterGraphInvocation, graph_invocations_offset) ||
          !scheduler_layout_reserve(
              &cursor, graph.templates_bytes, alignof(PercounterGraphTemplate), &next.graph_templates_offset
          ))))
        return false;
    // Each lane owns entire cache lines in the sampled task timing table.
    constexpr uint64_t timing_alignment = 128;
    static_assert(NUM_TASK_TIMING_SLOTS * sizeof(TaskTimingRecord) % timing_alignment == 0);
    if (task_timing_workers != 0 && !reserve(
                                        uint64_t{task_timing_workers} * NUM_TASK_TIMING_SLOTS, sizeof(TaskTimingRecord),
                                        timing_alignment, next.task_timing_offset
                                    ))
        return false;
    // Body counters are private device output, initialized by the owning Graph thread.
    if (!PERCOUNTER_RESERVE(task_count, PercounterCounter, counters_offset)) return false;
    next.upload_size = cursor - (task_count - table_task_count) * sizeof(PercounterCounter);

    if ((graph.invocation_count != 0 && !PERCOUNTER_RESERVE(1, PercounterGraphPrepare, graph_prepare_offset)) ||
        !PERCOUNTER_RESERVE(SCHEDULER_WORKER_CAPACITY, pto2::resident::AsyncGroupData, async_groups_offset) ||
        !PERCOUNTER_RESERVE(
            SCHEDULER_WORKER_CAPACITY * PERCOUNTER_ASYNC_CAPACITY, DeferredCompletionEntry, async_entries_offset
        ) ||
        !PERCOUNTER_RESERVE(defer_rows, PercounterAsyncCompletion, async_completions_offset) ||
        !scheduler_layout_checked_align(cursor, SCHEDULER_STATE_ALIGNMENT, &next.total_size))
        return false;

    if (profiling_level < 2) {
        *layout = next;
        return true;
    }

    cursor = 0;
    if (!PERCOUNTER_RESERVE(SCHEDULER_WORKER_CAPACITY, PercounterProfileBuffer, profile_buffers_offset) ||
        !PERCOUNTER_RESERVE(PLATFORM_MAX_AICPU_THREADS, PercounterAicpuTiming, aicpu_profile_offset) ||
        (graph.invocation_count != 0 &&
         !PERCOUNTER_RESERVE(graph.invocation_count, PercounterGraphProfile, graph_profiles_offset)))
        return false;
#undef PERCOUNTER_RESERVE
    next.profiling_upload_bytes = cursor;
    if (!scheduler_layout_checked_align(
            uint64_t{next.task_record_capacity} * percounter_task_record_bytes(profiling_level), 64,
            &next.task_record_stride
        ) ||
        !reserve(SCHEDULER_WORKER_CAPACITY, next.task_record_stride, 64, next.task_records_offset) ||
        !reserve(
            SCHEDULER_WORKER_CAPACITY * uint64_t{next.event_record_capacity}, sizeof(PercounterTaskEvent), 64,
            next.event_records_offset
        ))
        return false;
    if (profiling_level >= 3 && !reserve(
                                    SCHEDULER_WORKER_CAPACITY * uint64_t{SCHEDULER_SCALAR_RECORD_CAPACITY},
                                    sizeof(SchedulerScalarRecord), 64, next.scalar_records_offset
                                ))
        return false;
    if (!scheduler_layout_checked_align(cursor, SCHEDULER_STATE_ALIGNMENT, &next.profiling_bytes)) return false;
    *layout = next;
    return true;
}

/** Where a task goes, decided by which subtask slots it occupies. */
enum class TaskPlacement : uint8_t {
    AIC,          // mask 1: the cube core alone
    AIV,          // mask 2 or 4: one Vector kernel
    MIX,          // two or three slots of one cluster, together
    UNSUPPORTED,  // no active slot
};

// Classify the execution roles requested by the task.
inline TaskPlacement task_placement_from_active_mask(uint8_t active_mask, uint8_t *core_type_index) {
    if (core_type_index == nullptr) return TaskPlacement::UNSUPPORTED;
    if (active_mask == 1U) {
        *core_type_index = 0;
        return TaskPlacement::AIC;
    }
    if (active_mask == 2U || active_mask == 4U) {
        *core_type_index = 1;
        return TaskPlacement::AIV;
    }
    // Two or three of the three slots, which is every legal MIX shape: AIC+AIV0
    // (0b011), AIC+AIV1 (0b101), both AIV (0b110), all three (0b111).
    if (active_mask <= 7U && (active_mask & (active_mask - 1U)) != 0) {
        *core_type_index = 0;
        return TaskPlacement::MIX;
    }
    return TaskPlacement::UNSUPPORTED;
}

// One Vector kernel can use either physical Vector lane. A MIX role is fixed
// to its physical lane, and control rows use the first Vector role.
inline uint32_t calendar_logical_role(uint32_t active_mask, uint32_t lane) {
    if (active_mask == 0 || active_mask == 2U) return 1;
    if (active_mask == 4U) return 2;
    return lane;
}

/** The same mask as the lane bits upstream's shape checks take. */
inline LaneMask lane_mask_from_active_mask(uint8_t active_mask) {
    return {(active_mask & 1U) != 0, (active_mask & 2U) != 0, (active_mask & 4U) != 0};
}

/** One task, as the table builder needs to see it. */
struct TaskInput {
    // 0 for AIC and 1 for AIV. Ignored when `is_mix` is set: a MIX task occupies
    // two or three lanes of one cluster and belongs to no single core type.
    uint8_t core_type_index;
    bool is_mix;
    bool inline_completed;  // completed during bind and omitted from the calendar
    int32_t fanin_count;
    const int32_t *fanin_ids;  // producer task ids; may be null when count is 0
    int32_t block_num{1};
    // Each block contributes one completion credit per participating role.
    int32_t subtask_count{1};
    // Reserve distinct lanes for a cohort that can synchronize inside its kernel.
    bool sync_start{false};
    // Carries a dispatch predicate, evaluated on the lane before the kernel runs.
    bool has_predicate{false};
    // Index of the Graph invocation, or -1 for an ordinary task.
    int32_t graph_invocation{-1};
    // Actual kernels; a dependency-only block uses no kernel but still targets AIV.
    uint32_t active_mask{0};
    int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    bool barrier_resources_available{false};
    bool may_defer{false};
    bool phase_anchor{false};
    bool protects_resources{false};
    int32_t resource_count{0};
    const int32_t *resource_ids{nullptr};

    // The independent phase mover cannot move a resource component atomically.
    bool can_move_between_phases() const {
        return !may_defer && !phase_anchor && !protects_resources && resource_count == 0;
    }
};

// Fold only top-level joins with no payload, predicate or sync-start.
// Fixed-slot scratch pool: returning a lease moves into an existing slot without
// allocating, so destruction is strictly noexcept even under memory pressure.
template <typename T, size_t kMaxSlots = 8>
struct BoundedScratchPool {
    std::mutex mu;
    std::array<std::unique_ptr<T>, kMaxSlots> slots;

    std::unique_ptr<T> acquire() {
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto &slot : slots) {
                if (slot) return std::move(slot);
            }
        }
        return std::make_unique<T>();
    }

    void release(std::unique_ptr<T> item) noexcept {
        if (!item) return;
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto &slot : slots) {
                if (!slot) {
                    slot = std::move(item);
                    return;
                }
            }
        }
        item.reset();
    }
};

template <typename T, size_t kMaxSlots = 8>
struct BoundedScratchLease {
    BoundedScratchPool<T, kMaxSlots> &pool;
    std::unique_ptr<T> item;

    explicit BoundedScratchLease(BoundedScratchPool<T, kMaxSlots> &p) :
        pool(p),
        item(p.acquire()) {}
    ~BoundedScratchLease() noexcept { pool.release(std::move(item)); }
    BoundedScratchLease(const BoundedScratchLease &) = delete;
    BoundedScratchLease &operator=(const BoundedScratchLease &) = delete;
};

inline uint32_t advance_seen_epoch_base(std::vector<uint32_t> &seen, uint32_t &seen_base, size_t count) {
    if (count == 0) return seen_base;
    const uint32_t step = static_cast<uint32_t>(count);
    if (seen.size() < count || count >= UINT32_MAX || seen_base > UINT32_MAX - step - 1U) {
        seen.assign(std::max(seen.size(), count), 0U);
        seen_base = 0;
    }
    const uint32_t run_base = seen_base;
    seen_base += step;
    return run_base;
}

// Flat-storage control folding: unmodified tasks keep their original fanin_ids pointers,
// while modified consumers store merged rows in fanin_storage. Caller must keep both
// original fanin buffers and fanin_storage alive while tasks are read.
inline bool percounter_fold_dependency_tasks_flat(
    std::vector<TaskInput> &tasks, std::vector<int32_t> &fanin_storage, std::vector<int64_t> &folded,
    std::vector<uint32_t> *changed = nullptr
) {
    CalendarPlanningObserver::record(&CalendarPlanningStats::fold);
    fanin_storage.clear();
    folded.clear();
    if (changed) changed->clear();
    const size_t count = tasks.size();
    const auto is_control = [](const TaskInput &task) {
        return !task.inline_completed && task.graph_invocation < 0 && task.active_mask == 0 && task.block_num == 1 &&
               task.subtask_count == 1 && !task.has_predicate && !task.sync_start && !task.is_mix;
    };
    if (std::none_of(tasks.begin(), tasks.end(), is_control)) return true;

    struct FlatFoldScratch {
        std::vector<uint8_t> is_ctrl;
        std::vector<uint32_t> control_ids;
        std::vector<uint32_t> ctrl_slot;
        std::vector<uint32_t> consumer_count;
        std::vector<uint32_t> consumer_xor;
        std::vector<uint32_t> seen_mark;
        std::vector<uint8_t> active;
        std::vector<uint8_t> queued;
        std::vector<uint32_t> pending;
        std::vector<size_t> row_offset;
        std::vector<uint32_t> row_count;
        std::vector<uint32_t> modified_consumers;
        std::vector<int32_t> merged;
        std::vector<int32_t> affected;
    };
    static BoundedScratchPool<FlatFoldScratch> flat_fold_scratch_pool;
    BoundedScratchLease<FlatFoldScratch> lease(flat_fold_scratch_pool);
    auto &s = *lease.item;

    s.is_ctrl.assign(count, 0);
    s.control_ids.clear();
    s.ctrl_slot.assign(count, UINT32_MAX);
    uint32_t ctrl_count = 0;
    for (size_t id = 0; id < count; ++id) {
        if (is_control(tasks[id])) {
            s.is_ctrl[id] = 1;
            s.ctrl_slot[id] = ctrl_count++;
            s.control_ids.push_back(static_cast<uint32_t>(id));
        }
    }

    s.consumer_count.assign(ctrl_count, 0);
    s.consumer_xor.assign(ctrl_count, 0);
    s.seen_mark.assign(ctrl_count, 0);
    uint32_t mark_epoch = 0;
    const auto next_mark_epoch = [&]() -> uint32_t {
        if (++mark_epoch == 0) {
            std::fill(s.seen_mark.begin(), s.seen_mark.end(), 0U);
            mark_epoch = 1;
        }
        return mark_epoch;
    };

    for (size_t id = 0; id < count; ++id) {
        const auto &task = tasks[id];
        if (task.inline_completed) continue;
        if (task.fanin_count < 0 || (task.fanin_count > 0 && task.fanin_ids == nullptr)) return false;
        if (task.fanin_count == 0) continue;
        const auto consumer_id = static_cast<uint32_t>(id);
        const uint32_t epoch = next_mark_epoch();
        for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
            const int32_t producer = task.fanin_ids[edge];
            if (producer < 0 || static_cast<size_t>(producer) >= id) return false;
            const uint32_t cs = s.ctrl_slot[static_cast<size_t>(producer)];
            if (cs == UINT32_MAX || s.seen_mark[cs] == epoch) continue;
            s.seen_mark[cs] = epoch;
            ++s.consumer_count[cs];
            s.consumer_xor[cs] ^= consumer_id;
        }
    }

    const bool any_foldable = std::any_of(s.consumer_count.begin(), s.consumer_count.end(), [](uint32_t consumers) {
        return consumers <= 1;
    });
    if (!any_foldable) return true;

    s.active.resize(count);
    s.queued.assign(count, 0);
    s.pending.clear();
    for (size_t id = 0; id < count; ++id) {
        s.active[id] = static_cast<uint8_t>(!tasks[id].inline_completed);
    }
    for (const uint32_t ref : s.control_ids) {
        s.queued[ref] = 1;
        s.pending.push_back(ref);
    }

    constexpr size_t kUnmodifiedRow = SIZE_MAX;
    s.row_offset.assign(count, kUnmodifiedRow);
    s.row_count.assign(count, 0);
    s.modified_consumers.clear();

    struct RowSlice {
        const int32_t *data;
        size_t len;
    };
    const auto row_slice = [&](uint32_t id) -> RowSlice {
        if (s.row_offset[id] == kUnmodifiedRow) {
            return {tasks[id].fanin_ids, static_cast<size_t>(tasks[id].fanin_count)};
        }
        const uint32_t len = s.row_count[id];
        return {len == 0 ? nullptr : fanin_storage.data() + s.row_offset[id], len};
    };
    const auto add_row_consumers = [&](uint32_t consumer_id, const int32_t *row, size_t len) {
        if (len == 0) return;
        const uint32_t epoch = next_mark_epoch();
        for (size_t i = 0; i < len; ++i) {
            const uint32_t cs = s.ctrl_slot[static_cast<size_t>(row[i])];
            if (cs == UINT32_MAX || s.seen_mark[cs] == epoch) continue;
            s.seen_mark[cs] = epoch;
            ++s.consumer_count[cs];
            s.consumer_xor[cs] ^= consumer_id;
        }
    };
    const auto remove_row_consumers = [&](uint32_t consumer_id, const int32_t *row, size_t len) {
        if (len == 0) return;
        const uint32_t epoch = next_mark_epoch();
        for (size_t i = 0; i < len; ++i) {
            const uint32_t cs = s.ctrl_slot[static_cast<size_t>(row[i])];
            if (cs == UINT32_MAX || s.seen_mark[cs] == epoch) continue;
            s.seen_mark[cs] = epoch;
            --s.consumer_count[cs];
            s.consumer_xor[cs] ^= consumer_id;
        }
    };
    const auto enqueue = [&](uint32_t ref) {
        if (s.active[ref] && s.is_ctrl[ref] && !s.queued[ref]) {
            s.queued[ref] = 1;
            s.pending.push_back(ref);
        }
    };

    size_t pending_head = 0;
    while (pending_head < s.pending.size()) {
        const uint32_t ref = s.pending[pending_head++];
        s.queued[ref] = 0;
        const uint32_t ref_cs = s.ctrl_slot[ref];
        if (!s.active[ref] || ref_cs == UINT32_MAX || s.consumer_count[ref_cs] > 1) continue;
        const uint32_t consumer = s.consumer_count[ref_cs] == 0 ? UINT32_MAX : s.consumer_xor[ref_cs];

        if (consumer != UINT32_MAX) {
            const RowSlice consumer_row = row_slice(consumer);
            const RowSlice ref_row = row_slice(ref);
            s.merged.clear();
            s.merged.reserve(consumer_row.len + ref_row.len);
            for (size_t i = 0; i < consumer_row.len; ++i) {
                const int32_t producer = consumer_row.data[i];
                if (producer != static_cast<int32_t>(ref)) s.merged.push_back(producer);
            }
            if (ref_row.len != 0) s.merged.insert(s.merged.end(), ref_row.data, ref_row.data + ref_row.len);
            std::sort(s.merged.begin(), s.merged.end());
            s.merged.erase(std::unique(s.merged.begin(), s.merged.end()), s.merged.end());
            if (s.merged.size() > CHIP_MAX_FANIN) continue;
        }

        s.affected.clear();
        const RowSlice ref_row = row_slice(ref);
        if (ref_row.len != 0) {
            s.affected.insert(s.affected.end(), ref_row.data, ref_row.data + ref_row.len);
            remove_row_consumers(ref, ref_row.data, ref_row.len);
        }
        if (consumer != UINT32_MAX) {
            const RowSlice consumer_row = row_slice(consumer);
            if (consumer_row.len != 0) {
                s.affected.insert(s.affected.end(), consumer_row.data, consumer_row.data + consumer_row.len);
                remove_row_consumers(consumer, consumer_row.data, consumer_row.len);
            }
            const size_t new_offset = fanin_storage.size();
            fanin_storage.insert(fanin_storage.end(), s.merged.begin(), s.merged.end());
            if (s.row_offset[consumer] == kUnmodifiedRow) s.modified_consumers.push_back(consumer);
            s.row_offset[consumer] = new_offset;
            s.row_count[consumer] = static_cast<uint32_t>(s.merged.size());
            add_row_consumers(consumer, s.merged.data(), s.merged.size());
            enqueue(consumer);
        }
        s.active[ref] = 0;
        s.row_offset[ref] = 0;
        s.row_count[ref] = 0;
        folded.push_back(static_cast<int64_t>(ref));
        for (const int32_t producer : s.affected)
            enqueue(static_cast<uint32_t>(producer));
    }

    if (folded.empty()) return true;
    if (changed) *changed = s.modified_consumers;
    for (const uint32_t consumer : s.modified_consumers) {
        const uint32_t len = s.row_count[consumer];
        tasks[consumer].fanin_count = static_cast<int32_t>(len);
        tasks[consumer].fanin_ids = len == 0 ? nullptr : fanin_storage.data() + s.row_offset[consumer];
    }
    for (const int64_t id : folded) {
        auto &task = tasks[static_cast<size_t>(id)];
        task.fanin_count = 0;
        task.fanin_ids = nullptr;
        task.inline_completed = true;
    }
    return true;
}

// Materializes a complete owned per-task fanin table when any control task folds so
// callers that swap `rows` into phase storage keep valid pointers for every active task.
inline bool percounter_fold_dependency_tasks(
    std::vector<TaskInput> &tasks, std::vector<std::vector<int32_t>> &rows, std::vector<int64_t> &folded
) {
    std::vector<int32_t> flat_storage;
    if (!percounter_fold_dependency_tasks_flat(tasks, flat_storage, folded)) return false;
    if (folded.empty()) return true;
    rows.clear();
    rows.resize(tasks.size());
    for (size_t id = 0; id < tasks.size(); ++id) {
        if (tasks[id].inline_completed) continue;
        if (tasks[id].fanin_count > 0) {
            rows[id].assign(tasks[id].fanin_ids, tasks[id].fanin_ids + tasks[id].fanin_count);
            tasks[id].fanin_ids = rows[id].data();
        } else {
            tasks[id].fanin_ids = nullptr;
        }
    }
    return true;
}

template <typename T>
inline T *region_at(void *base, uint64_t offset) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(base) + offset);
}

inline bool collect_calendar_sinks(const std::vector<TaskInput> &tasks, std::vector<uint64_t> &sinks) {
    static BoundedScratchPool<std::vector<uint8_t>> consumed_pool;
    BoundedScratchLease<std::vector<uint8_t>> lease(consumed_pool);
    auto &consumed = *lease.item;
    consumed.assign(tasks.size(), 0);
    sinks.clear();
    for (size_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (task.inline_completed) continue;
        if (task.fanin_count < 0 || (task.fanin_count != 0 && task.fanin_ids == nullptr)) return false;
        for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
            const int32_t producer = task.fanin_ids[edge];
            if (producer < 0 || static_cast<size_t>(producer) >= id) return false;
            consumed[producer] = 1;
        }
    }
    for (size_t id = 0; id < tasks.size(); ++id)
        if (!tasks[id].inline_completed && !consumed[id]) sinks.push_back(id);

    return true;
}

template <typename ResolveEntry>
inline bool build_tables(
    const std::vector<uint64_t> &sinks, const PercounterLayout &layout, void *base, const ExternalAddresses &external,
    const GraphPlanInput &graph, ResolveEntry resolve_entry, const std::vector<GraphInstanceLayout> &instances = {},
    void *profiling = nullptr
) {
    if (base == nullptr || sinks.size() > layout.table_task_count || (graph.invocation_count && !sinks.empty()) ||
        graph.invocation_count != layout.graph_invocation_count ||
        (graph.template_count != 0 && graph.templates == nullptr) || instances.size() != graph.invocation_count ||
        (!instances.empty() &&
         (instances.front().body_base != layout.table_task_count ||
          uint64_t{instances.back().body_base} + instances.back().task_count != layout.task_count)) ||
        (layout.profiling_bytes != 0 && profiling == nullptr))
        return false;
    std::memset(base, 0, static_cast<size_t>(layout.upload_size));
    if (profiling != nullptr) std::memset(profiling, 0, static_cast<size_t>(layout.profiling_upload_bytes));
    if (layout.task_timing_offset != 0) {
        auto *timing = region_at<TaskTimingRecord>(base, layout.task_timing_offset);
        std::fill_n(timing, layout.task_timing_workers * NUM_TASK_TIMING_SLOTS, TaskTimingRecord{kPhaseUnset, 0});
    }
    auto *control = region_at<PercounterControl>(base, layout.control_offset);
    if (!sinks.empty()) {
        std::memcpy(region_at<uint64_t>(base, layout.sinks_offset), sinks.data(), sinks.size() * sizeof(uint64_t));
        control->sink_count = sinks.size();
    }

    uint64_t written = 0;
    for (size_t i = 0; i < graph.template_count; ++i) {
        const auto &body = graph.templates[i];
        if (body.template_offset != written || body.tasks.size() > SUB_TASK_MAX_NUM ||
            body.entry_count > body.tasks.size() * PLATFORM_CORES_PER_BLOCKDIM)
            return false;
        const auto bytes = body.entry_count * sizeof(uint64_t);
        if (sizeof(PercounterGraphTemplate) + bytes > layout.graph_templates_bytes - written) return false;
        auto *record = region_at<PercounterGraphTemplate>(base, layout.graph_templates_offset + written);
        *record = {static_cast<uint32_t>(body.tasks.size()), static_cast<uint32_t>(body.entry_count)};
        // Resolve into the upload itself. Repeated invocations share this template,
        // and neither a cached schedule nor a pending prepare owns any addresses.
        auto *cursor = reinterpret_cast<uint64_t *>(record + 1);
        const auto *end = cursor + body.entry_count;
        for (const auto &task : body.tasks) {
            if (task.active_mask >> PLATFORM_CORES_PER_BLOCKDIM) return false;
            for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
                if (!(task.active_mask & (1U << role))) continue;
                if (cursor == end) return false;
                const auto entry = resolve_entry(task.kernel_ids[role]);
                if (!entry) return false;
                *cursor++ = entry;
            }
        }
        if (cursor != end) return false;
        written += sizeof(*record) + bytes;
    }
    if (written != layout.graph_templates_bytes) return false;
    auto *invocations = region_at<PercounterGraphInvocation>(base, layout.graph_invocations_offset);
    auto *graph_profiles =
        profiling == nullptr ? nullptr : region_at<PercounterGraphProfile>(profiling, layout.graph_profiles_offset);
    for (size_t rank = 0; rank < instances.size(); ++rank) {
        const auto &instance = instances[rank];
        if (instance.template_index >= graph.template_count ||
            instance.task_count != graph.templates[instance.template_index].tasks.size())
            return false;
        invocations[rank].template_offset =
            layout.graph_templates_offset + graph.templates[instance.template_index].template_offset;
        invocations[rank].shell_task_id = instance.shell_task_id;
        invocations[rank].body_base = instance.body_base;
        invocations[rank].task_count = instance.task_count;
        if (graph_profiles != nullptr) {
            graph_profiles[rank].body_base = instance.body_base;
            graph_profiles[rank].shell_task_id = instance.shell_task_id;
        }
    }
    if (profiling != nullptr) {
        auto *buffers = region_at<PercounterProfileBuffer>(profiling, layout.profile_buffers_offset);
        for (uint32_t worker = 0; worker < SCHEDULER_WORKER_CAPACITY; ++worker) {
            auto &buffer = buffers[worker];
            buffer.task_capacity = layout.task_record_capacity;
            buffer.event_capacity = layout.event_record_capacity;
            buffer.event_records_offset = layout.event_records_offset +
                                          uint64_t{worker} * layout.event_record_capacity * sizeof(PercounterTaskEvent);
            buffer.task_records_offset = layout.task_records_offset + uint64_t{worker} * layout.task_record_stride;
            if (layout.scalar_records_offset != 0)
                buffer.scalar_records_offset = layout.scalar_records_offset + uint64_t{worker} *
                                                                                  SCHEDULER_SCALAR_RECORD_CAPACITY *
                                                                                  sizeof(SchedulerScalarRecord);
            buffer.physical_core_id = -1;
        }
    }
    control->task_count = layout.task_count;
    control->table_task_count = layout.table_task_count;
    control->sinks_offset = layout.sinks_offset;
    control->counters_offset = layout.counters_offset;
    control->mix_task_count = layout.mix_task_count;
    control->requires_mix_init = layout.requires_mix_init;
    control->graph_invocation_count = layout.graph_invocation_count;
    control->graph_invocations_offset = layout.graph_invocations_offset;
    control->graph_prepare_offset = layout.graph_prepare_offset;
    control->graph_storage_address = external.graph_storage;
    control->graph_storage_count = external.graph_storage_count;
    control->graph_templates_offset = layout.graph_templates_offset;
    control->graph_templates_bytes = layout.graph_templates_bytes;
    control->async_groups_offset = layout.async_groups_offset;
    control->async_entries_offset = layout.async_entries_offset;
    control->async_completions_offset = layout.async_completions_offset;
    control->async_completion_capacity = layout.async_completion_capacity;
    control->scheduler_timeout_cycles = SCHEDULER_TIMEOUT_CYCLES;
    control->profiling_level = layout.profiling_level;
    control->profiling_bytes = layout.profiling_bytes;
    control->profile_buffers_offset = layout.profile_buffers_offset;
    control->aicpu_profile_offset = layout.aicpu_profile_offset;
    control->graph_profiles_offset = layout.graph_profiles_offset;
    control->task_timing_offset = layout.task_timing_offset;
    return true;
}

}  // namespace simpler::percounter
