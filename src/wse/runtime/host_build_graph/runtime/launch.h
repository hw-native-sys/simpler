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
#include "wse/barrier_trace.h"
#include "wse/counter_types.h"

#include <cstdint>
#include <cstddef>
#include "calendar_sync.h"
#include "wse/dma_types.h"
#include "common/hardware_spec.h"
#include "scheduler/scheduler_graph.h"

inline constexpr uint32_t WSE_PE_PER_CORE = wse::PE_PER_CORE;

// Immutable host-published image. Mutable scheduling state belongs to the PE runtime.
struct WseBlockPlan {
    uint32_t core_id, thread_num;
    uint32_t thread_pes[WSE_PE_PER_CORE];
    uint32_t tensor_count, scalar_count;
    uint32_t group_mask;
    uint64_t tensors_offset, scalars_offset;
};

struct WseNodePlan {
    uint64_t entry;
    uint32_t blocks;
    uint32_t host_done;
    uint32_t has_predicate;
    uint32_t block_plan_count;
    uint64_t block_plans_offset;
    // Descriptor-relative array of producer node IDs. A producer completes after all its Blocks.
    uint32_t wait_count;
    uint32_t sync_start;
    uint64_t waits_offset;
    uint32_t counter_count;
    uint64_t counters_offset;
    uint32_t group_count;
    uint64_t groups_offset;
};

namespace wse {
// One row schedules one Block on its assigned Core.
struct CalendarRow {
    uint32_t task, block;
    // Unit-cost earliest start. This is an ordering witness, independent of wall time.
    uint32_t tick;
};
}  // namespace wse

struct WseGroupPlan {
    uint32_t id, member_count;
    uint64_t members_offset;
};
static_assert(std::is_trivially_copyable_v<WseGroupPlan> && std::is_standard_layout_v<WseGroupPlan>);

struct WseCounterPlan {
    uint64_t initial_value, key_offset, devices_offset;
    uint32_t key_bytes, device_count, wait_timeout_ms;
};
static_assert(std::is_trivially_copyable_v<WseCounterPlan> && std::is_standard_layout_v<WseCounterPlan>);
struct WseGraphDescriptor {
    SchedulerGraphView graph;
    uint64_t nodes_address;
    uint64_t expected_tasks;
    uint64_t descriptor_bytes;
    uint32_t calendar_core_count, calendar_row_count;
    // Descriptor-relative offsets to Core row boundaries and packed rows.
    uint64_t calendar_indices_offset, calendar_rows_offset;
    // Each (Core, PE) queue holds uint32_t indices into the Core Block rows.
    uint64_t pe_calendar_indices_offset, pe_calendar_rows_offset;
    uint32_t pe_calendar_row_count;
    uint32_t group_count;
    uint64_t groups_offset;
    uint32_t counter_count;
    uint64_t counters_offset;
};

enum class WseEventKind : uint32_t {
    CONFIG_READY,
    CORE_INIT,
    PE_READY,
    GO,
    BLOCK_BEGIN,
    BLOCK_END,
    TASK_DONE,
    QUIESCENT,
    CORE_RETIRED,
    RUN_DONE,
    STOP,
    BLOCK_SKIPPED,
    THREAD_BEGIN = 16,  // Numeric IDs are persisted in wse_events.jsonl.
    THREAD_END,
    INPUTS_READY,
    GROUP_START_READY,
    ROW_BEGIN,
    READY,
    READ_ROW,
    CHECK_PREDECESSORS,
    WAIT_PREDECESSORS,
    WAIT_GROUP_START,
    PREPARE_ARGUMENTS,
    RETIRE_ROW,
    ROW_RETIRED
};
struct WseEvent {
    uint64_t sequence;
    uint64_t task;
    uint64_t value;  // Duration in ns for scheduler phases, event-specific payload otherwise.
    uint32_t core;
    uint32_t pe;
    uint32_t block;
    WseEventKind kind;
    uint64_t monotonic_ns;
};

enum class WseSectionKind : uint32_t {
    LOCAL_TASK = 2,
    REGION_MAP = 4,
    TENSORS = 5,
    SCALARS = 6,
    DEPENDENCIES = 7,
    CORE_CONTROL = 8,
    BLOCK_QUEUE = 9,
    ALLOCATIONS = 10,
    PE_CALENDAR = 12,
    DMA_DESCRIPTORS,
    COUNTER_BINDINGS,
};
inline const char *wse_section_name(WseSectionKind kind) {
    switch (kind) {
    case WseSectionKind::COUNTER_BINDINGS:
        return "counter_bindings";
    case WseSectionKind::LOCAL_TASK:
        return "local_task";
    case WseSectionKind::REGION_MAP:
        return "region_map";
    case WseSectionKind::TENSORS:
        return "tensors";
    case WseSectionKind::SCALARS:
        return "scalars";
    case WseSectionKind::DEPENDENCIES:
        return "dependencies";
    case WseSectionKind::CORE_CONTROL:
        return "core_control";
    case WseSectionKind::BLOCK_QUEUE:
        return "block_queue";
    case WseSectionKind::ALLOCATIONS:
        return "allocations";
    case WseSectionKind::DMA_DESCRIPTORS:
        return "dma_descriptors";
    case WseSectionKind::PE_CALENDAR:
        return "pe_calendar";
    }
    return "unknown";
}
struct WseMemorySection {
    uint64_t address;
    uint64_t bytes;
    uint32_t owner;
    WseSectionKind kind;
};

struct WseRun;
extern "C" {
WseRun *wse_create_run_with_gm_windows(
    const WseGraphDescriptor *, uint32_t cores, const wse::SramRegion *, uint32_t region_count,
    const wse::SramAllocation *, uint32_t allocation_count, const WseCalendarBinding *sync, uint32_t swimlane_level,
    char *error, size_t error_size, const wse::DmaPort *dma_ports = nullptr,
    const wse::GlobalMemoryWindow *global_windows = nullptr, size_t global_window_count = 0,
    const wse::GroupPort *groups = nullptr, const wse::BarrierTracePort *trace = nullptr,
    const wse::CounterPort *counters = nullptr
);
uint64_t wse_runtime_used(const WseRun *, uint32_t core);
const WseMemorySection *wse_memory_sections(const WseRun *, uint64_t *count);
uint64_t wse_control_address(const WseRun *, uint32_t core);
void wse_destroy_run(WseRun *);
void wse_cancel_run(WseRun *);
int wse_execute_pe(WseRun *, uint32_t worker);
// UINT32_MAX selects logical completions emitted during host preparation.
const WseEvent *wse_run_events(const WseRun *, uint32_t worker, uint64_t *count);
uint64_t wse_completed_tasks(const WseRun *);
}
