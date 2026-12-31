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
struct ChipTaskStorage;

namespace simpler::percounter {

struct CalendarPlan;
struct CalendarBindings {
    using WaitKind = CalendarWaitKind;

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
        uint32_t role;
        uint32_t inline_wait_index{UINT32_MAX};
        uint32_t waits_offset{}, extra_offset{};

        CalendarDispatch record() const {
            CalendarDispatch dispatch{};
            dispatch.waits_offset = waits_offset;
            dispatch.extra_offset = extra_offset;
            dispatch.profile_task_id = global_task;
            return dispatch;
        }
    };

    struct ExtraPatch {
        uint32_t offset;
        uint32_t global_task;
    };

    struct FusedFanin {
        std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS> producers;
        uint32_t producer_count;
        uint32_t slot;
        uint32_t credits;
        uint32_t defer_mask;
    };

    std::vector<WaitPatch> waits;
    std::vector<DispatchPatch> dispatches;
    std::vector<ExtraPatch> extras;
    std::vector<FusedFanin> fused_fanins;
    std::vector<bool> barrier_only_completion;
    CalendarCompletionPlan completion;
    uint32_t fanin_slot_count{0};
    uint32_t dispatch_begin{}, dispatch_stride{}, auxiliary_end{};

    bool valid_dispatches() const;
};

struct CalendarImage : CalendarBindings {
    const CalendarBindings *fixed{};
    std::vector<GraphInstanceLayout> instances;
    uint32_t active_slices{};
    uint32_t exclusive_urma_task_count{};
    uint32_t fanin_slots{};
    uint32_t task_count{};  // Includes graph bodies. Host counter bindings cover only the outer table.
    std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS + 1> fusion_counts{};

    const CalendarBindings &bindings() const { return fixed ? *fixed : static_cast<const CalendarBindings &>(*this); }

    std::vector<std::byte> bytes;
    std::byte *upload{};
    CalendarHeader header{};

    std::byte *data() { return upload ? upload : bytes.data(); }
    const std::byte *data() const { return upload ? upload : bytes.data(); }
    std::vector<uint32_t> sample_offsets;
    std::array<uint64_t, 3> sync_widths{};
    bool uses_cluster_input_share{false};
    bool has_task_timing{false};
    std::array<uint32_t, 2> active_worker_end{};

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
        std::memcpy(data() + offset, &value, sizeof(T));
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
        std::memcpy(&result, data() + offset, sizeof(T));
        return result;
    }

private:
    template <class T>
    static constexpr bool is_wire_type = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;
};

// Offsets address the owning calendar's flat arrays. A Graph slot can
// interrupt the outer lanes, but owns no rows or plan from its child.
struct CalendarSpan {
    uint32_t first_lane{}, first_row{}, row_count{}, record_bytes{}, first_byte{};
    uint32_t first_task{}, task_count{}, binding_count{}, longest{};
    uint32_t first_exit{}, exit_count{}, exit_worker{};
    uint32_t exclusive_urma_task_count{};
    uint32_t first_member{}, member_count{};
    uint32_t first_chain{}, chain_count{}, max_credits{}, max_deferred{};
    uint32_t first_fusion{}, fusion_count{}, fanin_count{};
    uint32_t first_barrier{}, barrier_count{};
    uint32_t auxiliary_bytes{}, use_count{}, active_lanes{};
    uint32_t standalone_bindings{};
    uint32_t graph_tasks{}, graph_waits{}, graph_exits{}, graph_wait_count{};
    std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS + 1> fusion_counts{};
};

struct CalendarSource;

// Additive demands are scaled by reference count. Widths and flags are
// combined only once, even when a body is invoked many times.
struct CalendarResources {
    uint64_t credits{}, deferred{}, fanins{}, barriers{}, active_slices{}, exclusive_urma_task_count{};
    uint32_t chain_count{};
    std::array<uint64_t, 3> sync_widths{};
    std::array<uint64_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS + 1> fusion_counts{};
    bool uses_cluster_input_share{}, has_task_timing{}, has_deferred_tasks{};

    void add(const CalendarSource &source, const CalendarSpan &span, uint32_t references = 1);
};

struct CalendarSource {
    struct Task {
        uint32_t id;
        uint32_t rows;
        std::array<uint32_t, 3> bindings;
        CalendarCompletionPlan::TaskCounter counter;
        uint32_t first_wait{}, wait_count{}, barrier_wait_count{};
        uint32_t waits_offset{}, barrier_wait_offset{}, extra_offset{};
        int32_t timing_slot{TASK_TIMING_SLOT_NONE};
        uint8_t mask{};
        uint8_t defer_flags{};
        bool inline_wait{}, barrier_only{}, has_predicate{}, sync_start{};
    };
    struct LaneSummary {
        uint32_t rows, last_span, flags, sampled;
    };
    struct OrdinaryRecords {
        struct Position {
            int32_t invocation;
            uint32_t bindings{}, auxiliary{}, first_use{};
        };
        CalendarResources resources;
        CalendarBindings bindings;
        std::vector<std::byte> auxiliary;
        std::vector<CalendarCompletionUse> uses;
        std::vector<Position> positions;
        std::vector<LaneSummary> lanes;
        std::vector<uint32_t> boundaries, order, span_by_rank;
        uint32_t auxiliary_offset{}, initial_graph{}, boot_boundary{};
        bool boot_finish{};
    };
    std::unique_ptr<OrdinaryRecords> ordinary;
    // Graph rows include the body-local task, wait and exit tables at row-relative offsets.
    std::vector<std::byte> rows;
    std::vector<uint32_t> row_tasks;
    std::vector<CalendarLaneSlice> lanes;
    std::vector<uint8_t> lane_flags;
    std::vector<Task> tasks;
    std::vector<CalendarImage::WaitPatch> waits;
    std::vector<CalendarImage::FusedFanin> fusions;
    std::vector<uint32_t> exits;
    CalendarChainLinks links;
    std::vector<CalendarChain> chains;
    std::vector<CalendarChainMember> members;
    std::vector<CalendarBarrierKind> barriers;
    std::array<uint64_t, 3> sync_widths{};
    uint32_t workers{};
    bool uses_cluster_input_share{}, has_task_timing{}, has_deferred_tasks{};
};

struct CalendarSelection {
    const CalendarSource *source;
    const CalendarSpan *span;
    int32_t invocation{-1};
    bool sample{false};
    uint32_t previous_use{UINT32_MAX};  // Previous span selecting this Graph plan in execution order.
};

bool encode_calendar_rows(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, bool standalone, CalendarSource &source,
    CalendarSpan &span
);

// All offsets and borrowed sources in this layout expire with the bind.
struct CalendarUpload {
    struct Span {
        uint64_t argument_offset{};
        uint32_t rows{}, chains{}, members{}, bindings{}, auxiliary{}, pmu{}, base{}, sequence{}, fanin_base{};
        uint32_t slices{}, references{}, first_span{}, last_span{};
        bool sampled{};
    };
    struct Segments {
        std::vector<CalendarChain> chains;
        std::vector<CalendarChainMember> members;
    };
    std::vector<Segments> split;
    std::vector<Span> spans;
    const CalendarSource::OrdinaryRecords *outer{};
    std::vector<CalendarLane> lanes;
    uint32_t replica_stride{}, uses{};
    uint64_t graph_argument_bytes{}, graph_argument_base{};
};

bool encode_outer_records(
    CalendarSource &source, const std::vector<CalendarSelection> &inputs, uint32_t count, uint32_t graph_count
);

bool reserve_calendar_completion(
    const std::vector<CalendarSelection> &inputs, const CalendarResources &resources, uint32_t &count,
    CalendarUpload &upload
);

bool layout_calendar(
    const std::vector<CalendarSelection> &inputs, const GraphPlanInput &graphs, uint32_t outer_count, uint32_t clusters,
    const CalendarSource::OrdinaryRecords &outer, bool pmu, CalendarUpload &upload, CalendarImage &image
);

bool write_calendar(
    const std::vector<CalendarSelection> &inputs, const GraphPlanInput &graphs, const CalendarUpload &upload,
    CalendarImage &image, const SchedulerTaskMetadata *pmu_outer_tasks
);

// Resolve invocation-specific addresses in the caller's upload buffer.
bool bind_calendar_to_buffer(
    const CalendarImage &image, const PercounterLayout &layout, void *host, std::byte *host_calendar,
    size_t calendar_upload, const std::vector<uint64_t> &notifications, size_t first_notification,
    const ChipTaskStorage *tasks
);

CalendarWait range_completion_wait(const PercounterCounter &counter, uint32_t task);

}  // namespace simpler::percounter
