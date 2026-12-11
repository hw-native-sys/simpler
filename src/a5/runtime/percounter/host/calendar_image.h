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

#include <iosfwd>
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

enum class CalendarGuardSource { TaskDone, RowDone };

// RowDone names the original role/block row, even after it moves to another worker.
struct CalendarCompletionGuard {
    uint32_t producer;
    uint32_t before_row;
    CalendarGuardSource source{CalendarGuardSource::TaskDone};
};

// Checks lane order, declared fan-ins, local joins and cohort arrival together.
// A successful check still requires a proof for hardware handoffs, deferred
// completion, and any waits or placement restrictions inside the callable.
bool calendar_completion_guards_orderable(
    const CalendarPhase &phase, const CalendarPlan &plan, const std::vector<CalendarCompletionGuard> &guards
);

bool read_calendar_claim_contract(
    std::istream &input, uint64_t content_hash, uint32_t functions, std::vector<bool> &fixed
);

struct RangeCalendarInput {
    const CalendarPhase *phase;
    std::shared_ptr<const CalendarPlan> plan;
    bool sample;
    // Indexed by phase-local task. A set bit certifies that once all declared inputs are ready,
    // each block can run early, on any same-role worker, with no hidden effects or waits.
    const std::vector<bool> *movable_tasks{nullptr};
};

struct RangeCalendarImage {
    enum class WaitKind { COMPLETION, BARRIER_DEFER, PHASE_END, MATERIALIZED, FANIN, FUSED_FANIN, FUSED_PRODUCER };

    struct WaitPatch {
        uint32_t offset;
        WaitKind kind;
        uint32_t index;
        uint32_t target;
    };

    struct DispatchPatch {
        uint32_t offset;
        uint32_t global_task;
        int32_t shell;
        uint32_t role;
    };

    struct ExtraPatch {
        uint32_t offset;
        uint32_t global_task;
        int32_t shell;
    };

    struct PhaseEnd {
        uint32_t task{UINT32_MAX};
        uint32_t slot{UINT32_MAX};
        uint32_t contributors{0};
    };

    struct RangeTail {
        uint32_t range;
        uint32_t phase;
    };

    struct FusedFanin {
        std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS> producers;
        uint32_t producer_count;
        uint32_t slot;
        uint32_t credits;
        uint32_t defer_mask;
    };

    struct Claim {
        uint32_t offset;
        uint32_t task;
        uint32_t worker;
    };
    std::vector<Claim> claims;
    std::vector<std::byte> bytes;
    size_t lookup_table_bytes{0};
    std::vector<WaitPatch> waits;
    std::vector<DispatchPatch> dispatches;
    std::vector<ExtraPatch> extras;
    std::vector<PhaseEnd> phase_ends;
    std::vector<RangeTail> tails;
    std::vector<uint32_t> sample_offsets;
    std::vector<uint32_t> graph_shells;
    std::vector<FusedFanin> fused_fanins;
    std::vector<bool> barrier_only_completion;
    uint32_t barrier_kinds_offset{0};
    uint32_t barrier_count{0};
    CalendarCompletionPlan completion;
    std::array<uint64_t, 3> sync_widths{};
    uint32_t phase_slot_count{0};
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

bool bind_range_calendar(
    RangeCalendarImage &image, uint64_t base, const PercounterLayout &layout, void *host,
    const std::vector<uint64_t> &notifications
);

CalendarWait range_completion_wait(const PercounterCounter &counter, uint32_t task);

}  // namespace simpler::percounter
