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
 * The percounter scheduler's GM wire structs, shared by the host that builds
 * them, the AICPU that publishes the topology into them, and the AICore lanes
 * that read them.
 *
 * Host-only planning (the layout planner and the table builder) lives in
 * host/region_plan.h; this header is compiled by the AICore
 * target too, so it includes nothing host-only.
 *
 * Offsets are relative to the execution or profiling region that owns them.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernel_error_record.h"
#include "common/lane_mask.h"
#include "scheduler/ssbuf.h"
#include "invocation_context.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_types.h"

namespace simpler::percounter {

struct PercounterMixSignal {
    volatile uint32_t arrive[PLATFORM_CORES_PER_BLOCKDIM];
    volatile uint32_t release[PLATFORM_CORES_PER_BLOCKDIM];
};
static_assert(std::is_trivially_copyable_v<PercounterMixSignal> && std::is_standard_layout_v<PercounterMixSignal>);

struct alignas(64) PercounterSsbufRegion {
    PercounterMixSignal mix;
    volatile uint32_t start;
    // AIV0 publishes its one-based local row after the corresponding
    // hardware wait. One row may cross several distinct generations.
    volatile uint32_t vector_progress[3];
    // Only a completed Cube barrier may publish this ordinal.
    volatile uint32_t cube_exit;
    uint8_t reserved
        [PERCOUNTER_CONTEXT_SSBUF_OFFSET - PERCOUNTER_SSBUF_REGION_OFFSET - sizeof(PercounterMixSignal) -
         sizeof(start) - sizeof(vector_progress) - sizeof(cube_exit)];
    PercounterInvocationContextSlot contexts[PLATFORM_CORES_PER_BLOCKDIM];
};
static_assert(std::is_trivially_copyable_v<PercounterSsbufRegion> && std::is_standard_layout_v<PercounterSsbufRegion>);
static_assert(sizeof(PercounterSsbufRegion) <= PERCOUNTER_SSBUF_REGION_SIZE);
static_assert(
    offsetof(PercounterSsbufRegion, contexts) + PERCOUNTER_SSBUF_REGION_OFFSET == PERCOUNTER_CONTEXT_SSBUF_OFFSET
);

inline __aicore__ PERCOUNTER_SSBUF PercounterSsbufRegion *percounter_ssbuf_region(uint64_t hardware_base) {
    return reinterpret_cast<PERCOUNTER_SSBUF PercounterSsbufRegion *>(hardware_base + PERCOUNTER_SSBUF_REGION_OFFSET);
}

struct alignas(128) PercounterCounter {
    uint64_t completion_notify_address;
    uint32_t completion_notify_target;
    uint64_t function_addresses[PLATFORM_CORES_PER_BLOCKDIM];
    uint64_t arguments_address;
    uint64_t argument_replica_base;
    uint64_t predicate_address;
    CalendarArgumentPrefetch prefetch;
    uint64_t calendar_barrier_sim_arrived;
    uint64_t calendar_barrier_sim_entered;
    uint64_t calendar_predicate_decision;  // Replay generation and latched predicate verdict.
    uint16_t kernel_ids[PLATFORM_CORES_PER_BLOCKDIM];
};
static_assert(sizeof(PercounterCounter) == 128);
static_assert(std::is_trivially_copyable_v<PercounterCounter> && std::is_standard_layout_v<PercounterCounter>);

inline bool percounter_sync_widths_fit(const uint64_t *widths, uint64_t clusters) {
    return widths[0] <= clusters && widths[1] <= clusters && widths[2] <= clusters;
}

struct alignas(64) PercounterGraphTemplate {
    uint64_t task_count;
};
static_assert(
    std::is_trivially_copyable_v<PercounterGraphTemplate> && std::is_standard_layout_v<PercounterGraphTemplate>
);

enum class GraphPrepareState : uint32_t {
    Unlocalized = 0,
    Localized = 1,
    Materialized = 2,
};

// Each invocation owns its preparation record.
struct alignas(64) PercounterGraphInvocation {
    uint64_t template_offset;
    // Host task that owns the invocation storage and boundary arguments.
    uint64_t shell_task_id;
    // Percounter id of body task 0; body task i is `body_base + i`.
    uint64_t body_base;
    uint32_t task_count;
    uint32_t next_local_task;
    uint32_t completed_tasks;
    GraphPrepareState prep_state;
    uint32_t entry_boundary;
};
static_assert(sizeof(PercounterGraphInvocation) == 64, "a graph invocation owns exactly one cache line");
static_assert(
    std::is_trivially_copyable_v<PercounterGraphInvocation> && std::is_standard_layout_v<PercounterGraphInvocation>
);

struct alignas(64) PercounterGraphProfile {
    uint64_t shell_task_id;
    uint64_t body_base;
    uint64_t materialize_start_cycles;
    uint64_t materialize_end_cycles;
    uint64_t materializer_thread_id;
};
static_assert(
    std::is_trivially_copyable_v<PercounterGraphProfile> && std::is_standard_layout_v<PercounterGraphProfile>
);
static_assert(sizeof(PercounterGraphProfile) == 64);

inline constexpr uint64_t PERCOUNTER_GRAPH_READY_FAILED = 1;
inline constexpr uint32_t PERCOUNTER_GRAPH_READY_STEP_SHIFT = 1;

// Each physical cluster polls its own 128-byte L2 sector so only its two local
// lanes read the same line when checking Graph entry readiness.
// Encodes `(published_steps << PERCOUNTER_GRAPH_READY_STEP_SHIFT) | failed`.
struct alignas(128) PercounterGraphReadySector {
    uint64_t state;
};
static_assert(sizeof(PercounterGraphReadySector) == 128);
static_assert(
    std::is_trivially_copyable_v<PercounterGraphReadySector> && std::is_standard_layout_v<PercounterGraphReadySector>
);

struct PercounterLaneAssemblyCursor {
    uint32_t range_index;
    uint32_t row_cursor;
    uint32_t boundary;
    uint32_t waits;
    uint32_t wait_count;
};
static_assert(
    std::is_trivially_copyable_v<PercounterLaneAssemblyCursor> &&
    std::is_standard_layout_v<PercounterLaneAssemblyCursor>
);

// The cursors distribute segmented lane assembly, invocation localization, body-task chunks and ordered publication.
struct alignas(128) PercounterGraphPrepare {
    uint64_t next_localize_step;
    uint64_t next_bind_step;
    uint64_t published_step;
    uint64_t publish_lock;
    uint64_t scheduled_graph_steps;
    uint64_t lane_cut_claim;
    uint32_t assembled_lane_cut;
    uint32_t completed_lane_workers;
    uint32_t lane_cut_lock;
    uint32_t lazy_cursor_base_cut;
    alignas(64) uint64_t error;
    uint64_t error_claim;
    uint64_t error_invocation;
    uint64_t aborted;
    uint64_t test_hold_waiter_observed;
    alignas(64) PercounterLaneAssemblyCursor lane_cursors[SCHEDULER_WORKER_CAPACITY];
    alignas(128) PercounterGraphReadySector cluster_ready[SCHEDULER_CLUSTER_CAPACITY];
};
static_assert(
    std::is_trivially_copyable_v<PercounterGraphPrepare> && std::is_standard_layout_v<PercounterGraphPrepare>
);

struct alignas(64) PercounterAicpuTiming {
    uint64_t ready_publish_start_cycles;
    uint64_t ready_publish_end_cycles;
    uint64_t observe_start_cycles;
    uint64_t sinks_observed_cycles;
    uint64_t observe_end_cycles;
    uint64_t shutdown_start_cycles;
    uint64_t shutdown_end_cycles;
    uint64_t graph_prepare_start_cycles;
    uint64_t graph_prepare_end_cycles;
    uint64_t graph_tasks_prepared;
    uint64_t calendar_bytes_written;
};
static_assert(std::is_trivially_copyable_v<PercounterAicpuTiming> && std::is_standard_layout_v<PercounterAicpuTiming>);

// Calendar plan and DFX key: [block count:16, block index:16, task ID:32].
inline constexpr uint32_t PERCOUNTER_ORDER_BLOCK_IDX_SHIFT = 32;
inline constexpr uint32_t PERCOUNTER_ORDER_BLOCK_NUM_SHIFT = 48;
inline constexpr uint64_t PERCOUNTER_ORDER_TASK_MASK = 0xffffffffULL;
inline constexpr uint64_t PERCOUNTER_ORDER_BLOCK_MASK = 0xffffULL;

inline __aicore__ uint64_t percounter_order_entry(int64_t task_id, int32_t block_idx, int32_t block_num) {
    return ((static_cast<uint64_t>(block_num) & PERCOUNTER_ORDER_BLOCK_MASK) << PERCOUNTER_ORDER_BLOCK_NUM_SHIFT) |
           ((static_cast<uint64_t>(block_idx) & PERCOUNTER_ORDER_BLOCK_MASK) << PERCOUNTER_ORDER_BLOCK_IDX_SHIFT) |
           (static_cast<uint64_t>(task_id) & PERCOUNTER_ORDER_TASK_MASK);
}

inline __aicore__ int64_t percounter_order_task_id(uint64_t entry) {
    return static_cast<int64_t>(entry & PERCOUNTER_ORDER_TASK_MASK);
}

inline __aicore__ int32_t percounter_order_block_idx(uint64_t entry) {
    return static_cast<int32_t>((entry >> PERCOUNTER_ORDER_BLOCK_IDX_SHIFT) & PERCOUNTER_ORDER_BLOCK_MASK);
}

inline __aicore__ int32_t percounter_order_block_num(uint64_t entry) {
    return static_cast<int32_t>((entry >> PERCOUNTER_ORDER_BLOCK_NUM_SHIFT) & PERCOUNTER_ORDER_BLOCK_MASK);
}

struct CalendarSink {
    uint64_t address;
    uint64_t target;
};
static_assert(std::is_trivially_copyable_v<CalendarSink> && std::is_standard_layout_v<CalendarSink>);

struct alignas(128) PercounterControl {
    uint64_t task_count;
    // Top-level sinks: the tasks no task in the table consumes. Every task
    // reaches one along consumer edges, so their completion covers the graph.
    uint64_t sink_count;
    uint64_t sinks_offset;
    uint64_t mix_task_count;
    uint64_t max_sync_blocks[3];
    uint64_t table_task_count;
    uint64_t graph_invocation_count;
    uint64_t graph_invocations_offset;
    uint64_t graph_prepare_offset;
    uint64_t requires_mix_init;
    uint64_t counters_offset;
    uint64_t lane_error;
    uint64_t graph_storage_address;
    uint64_t graph_storage_count;
    uint64_t callable_addresses_address;
    uint64_t callable_addresses_count;
    uint64_t calendar_offset;
    uint64_t args_dump_offset;
    uint64_t image_bytes;
    uint64_t lane_errors_offset;
    uint64_t profiling_level;
    uint64_t profiling_address;
    uint64_t profiling_bytes;
    uint64_t profile_buffers_offset;
    uint64_t graph_profiles_offset;
    uint64_t lane_error_claim;
    uint64_t lane_error_task;
    uint64_t lane_error_detail;

    // The host requests a cold PGO sample. Only successful completion validates it.
    // This cache line occupies padding before the shared AICore counters.
    alignas(64) uint32_t calendar_sample_armed;
    uint32_t calendar_sample_complete;
    uint64_t test_hold_ready_step;  // Set only in the fault test's staged image. Zero disables the hold.

    // Only the first failing lane writes this before publishing lane_error.
    kernel_validation::Failure kernel_failure;

    alignas(128) uint64_t aicpu_profile_offset;
    uint64_t task_timing_offset;  // Optional task-timing tail with one private row per lane.
    // Address of tasks.initial_storage, read once after START. Zero selects absolute Calendar references.
    uint64_t argument_base_field;
    // AICPU clears the owner before START. Worker zero publishes its ACSQ after resetting all groups.
    uint64_t groups_ready;
    uint32_t completion_groups;
    // The host upload clears these before either processor starts, including on replay.
    alignas(64) uint32_t rejected_exit[PLATFORM_MAX_CORES];
    // Published by AICPU before START; untouched by AICore Scalar DCache before START
    // so cached post-START reads observe topology and timeout without extra DCCI or bypass loads.
    alignas(128) uint64_t cluster_count;
    uint64_t scheduler_timeout_cycles;
    uint8_t dispatch_replica_by_worker[PLATFORM_MAX_CORES];
};
static_assert(offsetof(PercounterControl, cluster_count) % 128 == 0);
static_assert(sizeof(PercounterControl) == 1024);
static_assert(offsetof(PercounterControl, kernel_failure) % 64 + sizeof(kernel_validation::Failure) <= 64);
static_assert(
    std::is_trivially_copyable_v<kernel_validation::Failure> && std::is_standard_layout_v<kernel_validation::Failure>
);
static_assert(std::is_trivially_copyable_v<PercounterControl> && std::is_standard_layout_v<PercounterControl>);

inline __aicore__ const __gm__ CalendarRangeHeader *calendar_header_at(const __gm__ PercounterControl *control) {
    return reinterpret_cast<const __gm__ CalendarRangeHeader *>(
        reinterpret_cast<const __gm__ uint8_t *>(control) + control->calendar_offset
    );
}

inline __aicore__ uint64_t calendar_capacity(const __gm__ PercounterControl *control) {
    const auto offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarRangeHeader) || offset > control->image_bytes) return 0;
    return control->image_bytes - offset;
}

}  // namespace simpler::percounter
