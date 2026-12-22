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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "calendar_completion.h"
#include "scheduler/calendar_wire.h"

struct SchedulerTaskMetadata;

namespace simpler::percounter {

struct CalendarPlan;
struct CalendarCache;

struct RangeCalendarInput {
    const CalendarPhase *phase;
    std::shared_ptr<const CalendarPlan> plan;
    bool sample{false};
    // False for one-shot ephemeral plans and borrowed in-flight REUSE plans:
    // may read existing live templates for this bind, but must not write back
    // into phase_templates or admit full range_images.
    bool cacheable{true};
    // Repeated invocations share a scheduled body. The outer slot supplies the current invocation index.
    std::shared_ptr<const CalendarPhase> graph_body{};
    const CalendarPhase *execution_phase() const { return graph_body ? graph_body.get() : phase; }
};

struct RangeCalendarImage {
    enum class WaitKind { COMPLETION, BARRIER_DEFER, FANIN, FUSED_FANIN, FUSED_PRODUCER };

    struct WaitPatch {
        uint32_t offset;
        WaitKind kind;
        uint32_t index;
        uint32_t target;
        bool inlined{false};
    };

    struct DispatchPatch {
        uint32_t offset;
        uint32_t global_task;
        bool graph_body;
        uint32_t role;
        uint32_t replica_stride;
        uint32_t inline_wait_index{UINT32_MAX};
    };

    struct ExtraPatch {
        uint32_t offset;
        uint32_t global_task;
        bool graph_body;
    };

    struct FusedFanin {
        std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS> producers;
        uint32_t producer_count;
        uint32_t slot;
        uint32_t credits;
        uint32_t defer_mask;
    };

    std::vector<std::byte> bytes;
    std::vector<WaitPatch> waits;
    std::vector<DispatchPatch> dispatches;
    std::vector<ExtraPatch> extras;
    std::vector<uint32_t> sample_offsets;
    std::vector<FusedFanin> fused_fanins;
    std::vector<bool> barrier_only_completion;
    uint32_t barrier_kinds_offset{0};
    uint32_t barrier_count{0};
    uint32_t exclusive_urma_task_count{0};
    CalendarCompletionPlan completion;
    std::array<uint64_t, 3> sync_widths{};
    uint32_t fanin_slot_count{0};
    bool uses_cluster_input_share{false};
    bool has_task_timing{false};
    std::array<uint32_t, 2> range_worker_end{};

    template <class T>
    uint32_t allocate(size_t count) {
        if (count == 0) return 0;
        const uint64_t offset = (bytes.size() + alignof(T) - 1) & ~uint64_t{alignof(T) - 1};
        if (offset == 0 || offset > UINT32_MAX || count > (UINT32_MAX - offset) / sizeof(T)) return 0;
        bytes.resize(offset + count * sizeof(T));
        return static_cast<uint32_t>(offset);
    }

    template <class T>
    void store(uint32_t offset, const T &value) {
        static_assert(is_wire_type<T>);
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }

    template <class Table>
    uint32_t append_table(const Table &table) {
        using T = typename Table::value_type;
        static_assert(is_wire_type<T>);
        const uint32_t offset = allocate<T>(table.size());
        if (offset != 0) std::memcpy(bytes.data() + offset, table.data(), table.size() * sizeof(T));
        return offset;
    }

    template <class T>
    T load(uint32_t offset) const {
        static_assert(is_wire_type<T>);
        T result;
        std::memcpy(&result, bytes.data() + offset, sizeof(T));
        return result;
    }

private:
    template <class T>
    static constexpr bool is_wire_type = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;
};

bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks = nullptr
);

// Selected plans are immutable once published. Phase and Graph storage is borrowed only for this call.
// Full-image range_images admission requires a non-zero published outer_plan_uid; passing 0 skips
// full-image admission while still reusing and retaining per-phase templates by plan_uid.
bool build_cached_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks, CalendarCache *cache,
    uint64_t outer_plan_uid = 0
);

enum class RangeCalendarLookupStatus : uint8_t { HIT, MISS, ERROR };

// Validate phase dimensions and look up a reusable full RangeCalendarImage without
// requiring `phase->tasks` or `phase->fanins` to be materialized on a cache hit.
RangeCalendarLookupStatus lookup_cached_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, std::shared_ptr<const RangeCalendarImage> *out_cached,
    const SchedulerTaskMetadata *pmu_outer_tasks, CalendarCache *cache, uint64_t outer_plan_uid
);

// Zero-copy variant shared by both ordinary and Graph submissions:
// - With a cache and a published outer_plan_uid, non-empty inputs with only cacheable, non-sampling phases return
//   the immutable image in *out_cached (leaving *out_owned untouched) on both cache hits and
//   cacheable first-build misses.
// - On bypassed builds (no cache or outer plan, empty inputs, or any non-cacheable or sampling phase),
//   populates *out_owned and clears *out_cached.
// - If expected_plan_eviction_generation is provided (or snapshotted before lock-free assembly)
//   and cache->plan_eviction_generation advances before writeback, the built image is still
//   returned for the current run without retaining stale entries in either range_images or
//   phase_templates.
bool build_cached_range_calendar_shared(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, std::shared_ptr<const RangeCalendarImage> *out_cached, RangeCalendarImage *out_owned,
    const SchedulerTaskMetadata *pmu_outer_tasks, CalendarCache *cache, uint64_t outer_plan_uid,
    const uint64_t *expected_plan_eviction_generation = nullptr
);

bool bind_range_calendar(
    RangeCalendarImage &image, const PercounterLayout &layout, void *host, const std::vector<uint64_t> &notifications
);

// Bind immutable range calendar metadata directly onto a pre-populated destination buffer
// (host_calendar[0..calendar_upload)), avoiding an intermediate clone of image.bytes.
bool bind_range_calendar_to_buffer(
    const RangeCalendarImage &image, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &notifications
);

CalendarWait range_completion_wait(const PercounterCounter &counter, uint32_t task);

}  // namespace simpler::percounter
