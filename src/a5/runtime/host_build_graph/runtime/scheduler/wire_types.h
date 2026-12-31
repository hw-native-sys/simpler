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

#include "async_completion_types.h"
#include "common/dma_workspace.h"
#include "common/lane_mask.h"
#include "scheduler/ssbuf.h"
#include "invocation_context.h"
#include "platform_comm/urma_run_binding.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_types.h"

namespace simpler::percounter {

struct PercounterMixSignal {
    volatile uint32_t arrive[PLATFORM_CORES_PER_BLOCKDIM];
    volatile uint32_t release[PLATFORM_CORES_PER_BLOCKDIM];
};

struct alignas(64) PercounterSsbufRegion {
    PercounterMixSignal mix;
    volatile uint32_t start[PLATFORM_AIV_CORES_PER_BLOCKDIM];
    volatile uint32_t cube_progress;
    // AIV0 publishes its one-based local row after the corresponding
    // hardware wait. One row may cross several distinct generations.
    volatile uint32_t vector_progress[3];
    // cube_progress can be visible before the other Cubes finish.
    // Only a completed Cube barrier may publish this ordinal.
    volatile uint32_t cube_exit;
    uint8_t reserved
        [PERCOUNTER_CONTEXT_SSBUF_OFFSET - PERCOUNTER_SSBUF_REGION_OFFSET - sizeof(PercounterMixSignal) -
         sizeof(start) - sizeof(cube_progress) - sizeof(vector_progress) - sizeof(cube_exit)];
    PercounterInvocationContextSlot contexts[PLATFORM_CORES_PER_BLOCKDIM];
};
static_assert(sizeof(PercounterSsbufRegion) <= PERCOUNTER_SSBUF_REGION_SIZE);
static_assert(
    offsetof(PercounterSsbufRegion, contexts) + PERCOUNTER_SSBUF_REGION_OFFSET == PERCOUNTER_CONTEXT_SSBUF_OFFSET
);

inline __aicore__ PERCOUNTER_SSBUF PercounterSsbufRegion *percounter_ssbuf_region(uint64_t hardware_base) {
    return reinterpret_cast<PERCOUNTER_SSBUF PercounterSsbufRegion *>(hardware_base + PERCOUNTER_SSBUF_REGION_OFFSET);
}

inline constexpr uint32_t CALENDAR_DEFER_SLOT_BITS = 64;

// Each task publishes its defer list or bitmap in a separate GM atomic sector.
struct alignas(128) PercounterCounter {
    uint64_t completion_notify_address;
    uint64_t calendar_defer_head;  // Published block bits for fixed slots, list head otherwise.
    uint32_t completion_notify_target;
    uint32_t calendar_defer_bit;
    uint64_t function_addresses[PLATFORM_CORES_PER_BLOCKDIM];
    uint64_t arguments_address;
    uint64_t first_argument_copy_address;  // Device address of the first copied vector, past its descriptors.
    uint64_t predicate_address;
    CalendarArgumentPrefetch prefetch;
    uint64_t calendar_barrier_defer_pending;
    uint64_t calendar_barrier_sim_arrived;
    uint64_t calendar_barrier_sim_entered;
    uint64_t calendar_predicate_decision;  // Replay generation and latched predicate verdict.
    uint16_t kernel_ids[PLATFORM_CORES_PER_BLOCKDIM];
    uint64_t calendar_slot_base;  // One-based first completion record. Zero selects the list.
};
static_assert(sizeof(PercounterCounter) == 128);
static_assert(offsetof(PercounterCounter, calendar_slot_base) == 120);
static_assert(std::is_trivially_copyable_v<PercounterCounter> && std::is_standard_layout_v<PercounterCounter>);

inline constexpr uint32_t PERCOUNTER_ASYNC_CAPACITY = MAX_COMPLETIONS_PER_TASK;
static_assert(PERCOUNTER_ASYNC_CAPACITY <= 64);

inline constexpr uint32_t PERCOUNTER_ASYNC_EXCLUSIVE_URMA_ROW = 1U;

// One physical invocation can append at most one completion record.
struct alignas(128) PercounterAsyncCompletion {
    uint64_t calendar_defer_owner;
    uint64_t next;
    uint64_t pending_mask;
    uint64_t completion_add_cmd;
    uint64_t calendar_sample;
    uint32_t urma_sender_plus_one;  // Source AIV; any lane may observe this record.
    uint32_t flags;
    alignas(64) DeferredCompletionEntry entries[PERCOUNTER_ASYNC_CAPACITY];
};
static_assert(sizeof(PercounterAsyncCompletion) == 2176);
static_assert(offsetof(PercounterAsyncCompletion, calendar_defer_owner) == 0);
static_assert(offsetof(PercounterAsyncCompletion, flags) == 44);
static_assert(offsetof(PercounterAsyncCompletion, urma_sender_plus_one) < 64);
static_assert(
    std::is_trivially_copyable_v<PercounterAsyncCompletion> && std::is_standard_layout_v<PercounterAsyncCompletion>
);

inline bool percounter_sync_widths_fit(const uint64_t *widths, uint64_t clusters, uint64_t aivs_per_cluster) {
    return widths[0] <= clusters && widths[1] <= clusters * aivs_per_cluster && widths[2] <= clusters;
}

// The header is followed by one entry address per active role in task and
// AIC/AIV0/AIV1 order. Invocations of the same template share this slice.
struct alignas(uint64_t) PercounterGraphTemplate {
    uint32_t task_count;
    uint32_t entry_count;
};
static_assert(sizeof(PercounterGraphTemplate) == sizeof(uint64_t));
static_assert(
    std::is_trivially_copyable_v<PercounterGraphTemplate> && std::is_standard_layout_v<PercounterGraphTemplate>
);

enum : uint32_t {
    PERCOUNTER_GRAPH_PREP_PENDING = 0,
    PERCOUNTER_GRAPH_PREP_MATERIALIZED = 1,
};

// Each invocation owns its preparation record.
struct alignas(64) PercounterGraphInvocation {
    uint64_t template_offset;
    // Host task that owns the invocation storage and boundary arguments.
    uint64_t shell_task_id;
    // Percounter id of body task 0; body task i is `body_base + i`.
    uint64_t body_base;
    uint32_t task_count;
    uint32_t prep_state;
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
    uint64_t prefix_ticks;
    uint64_t completion_relocate_ticks;
    uint64_t task_bind_ticks;
};
static_assert(sizeof(PercounterGraphProfile) == 64);
static_assert(
    std::is_trivially_copyable_v<PercounterGraphProfile> && std::is_standard_layout_v<PercounterGraphProfile>
);

inline constexpr uint64_t PERCOUNTER_GRAPH_READY_FAILED = 1;
inline constexpr uint32_t PERCOUNTER_GRAPH_READY_STEP_SHIFT = 1;

// Each physical cluster polls its own 128-byte L2 sector so at most three local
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
    uint32_t span_index;
    uint32_t row_cursor;
};

// Graph claims follow calendar order. Publication also waits for the corresponding lane segments.
struct alignas(128) PercounterGraphPrepare {
    uint64_t next_graph_step;
    uint64_t published_step;
    uint64_t publish_lock;
    uint64_t scheduled_graph_steps;
    uint64_t lane_cut_claim;
    uint32_t assembled_lane_cut;
    uint32_t completed_lane_workers;
    uint32_t lane_cut_lock;
    uint32_t completion_cursors[PLATFORM_MAX_AICPU_THREADS];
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

// A synchronous launch can carry its final notification targets directly.
struct CalendarSink {
    uint64_t address;
    uint64_t target;
};

// The Graph packet carries one input per outer task, indexed by the original task ID.
struct CalendarCounterInput {
    uint64_t completion_notify_address;
    uint32_t completion_notify_target;
    uint32_t calendar_defer_bit;
    uint64_t calendar_slot_base;
};
static_assert(sizeof(CalendarCounterInput) == 24);
static_assert(std::is_trivially_copyable_v<CalendarCounterInput> && std::is_standard_layout_v<CalendarCounterInput>);

// Invocation and template offsets match GM. Timing rows exist only in GM.
inline constexpr uint64_t calendar_counter_inputs_offset(uint64_t task_timing_offset, uint64_t counters_offset) {
    return task_timing_offset ? task_timing_offset : counters_offset;
}

struct alignas(64) CalendarLaunch {
    uint64_t workspace_bytes;
    uint64_t async_groups_offset;
    uint64_t async_entries_offset;
    uint64_t fallback_argument_words;  // Writable argument words for launches exceeding the RTS relocation table.
    uint64_t argument_base_field;
    uint64_t max_sync_blocks[3];
    uint64_t mix_task_count;
    uint64_t sink_count;
    uint64_t calendar_bytes;

    // Graph launches append initial scheduler values after the immutable source.
    // Only the auxiliary waits and diagnostic outputs need writable storage.
    uint64_t state_bytes;
    uint64_t auxiliary_offset;
    uint64_t auxiliary_bytes;
    uint64_t has_pmu;

    static constexpr uint64_t state_offset(uint64_t source_bytes) {
        return (sizeof(CalendarLaunch) + source_bytes + 127) & ~uint64_t{127};
    }

    static constexpr uint64_t rows_offset(uint64_t sinks) {
        return (sizeof(CalendarLaunch) + sinks * sizeof(CalendarSink) + 63) & ~uint64_t{63};
    }
};
static_assert(sizeof(CalendarLaunch) == 128);
static_assert(offsetof(CalendarLaunch, argument_base_field) == 32);
static_assert(std::is_trivially_copyable_v<CalendarLaunch> && std::is_standard_layout_v<CalendarLaunch>);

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
    uint64_t graph_templates_offset;
    uint64_t graph_templates_bytes;
    uint64_t calendar_offset;
    uint64_t args_dump_offset;
    uint64_t image_bytes;
    // One registration scratch per physical lane. The device binds it to the current START.
    uint64_t async_groups_offset;
    uint64_t async_entries_offset;
    uint64_t fallback_argument_words;  // Writable argument words for launches exceeding the RTS relocation table.
    uint64_t async_completions_offset;
    uint64_t async_completion_capacity;
    uint64_t profiling_level;
    uint64_t profiling_address;
    uint64_t profiling_bytes;
    uint64_t profile_buffers_offset;
    uint64_t graph_profiles_offset;
    uint64_t lane_error_claim;
    uint64_t lane_error_task;
    uint64_t lane_error_detail;
    UrmaRunBindings urma;
    uint64_t urma_report_address;  // Owned by the queue lease, outside the replayable image.

    uint64_t async_slot_rows;    // Fixed slots occupy the end of the completion array.
    uint64_t async_list_cursor;  // Mixed runs allocate list records from the front.

    // An independently leased GM region for this invocation's PGO feedback.
    alignas(64) uint64_t calendar_sample_base;
    uint64_t test_hold_ready_step;  // Set only in the fault test's staged image. Zero disables the hold.

    // Only the first failing lane writes this before publishing lane_error.
    kernel_validation::Failure kernel_failure;

    // Actual registrations, including fixed slots, precede their completion credits.
    // Both counters are monotone; equality after all blocks ran permits exit.
    alignas(128) uint64_t async_registered;
    uint64_t async_settled;
    uint64_t aicpu_profile_offset;
    uint64_t task_timing_offset;  // Optional task-timing tail with one private row per lane.
    // Address of tasks.initial_storage, read once after START. Zero selects absolute Calendar references.
    uint64_t argument_base_field;
    // Borrowed after START. Zero selects the writable Calendar in the workspace.
    uint64_t packet_calendar;
    uint64_t packet_calendar_bytes;
    uint64_t packet_sinks;
    // Workspace publications clear these slots. Packet launches use the shared worker allocation.
    alignas(64) uint32_t rejected_exit[PLATFORM_MAX_CORES];
    // AICPU binds these borrowed addresses for one Graph launch.
    uint64_t packet_graph_inputs;
    uint64_t packet_counter_inputs;
    // Published by AICPU before START; untouched by AICore Scalar DCache before START
    // so cached post-START reads observe topology and timeout without extra DCCI or bypass loads.
    alignas(128) uint64_t cluster_count;
    uint64_t aiv_per_cluster;
    uint64_t scheduler_timeout_cycles;
    uint64_t dma_workspace[DMA_WORKSPACE_KIND_COUNT];
    uint8_t dispatch_replica_by_worker[PLATFORM_MAX_CORES];
};
static_assert(
    offsetof(PercounterControl, async_registered) % 128 == 0,
    "the deferred-group counts are the atomics lanes write; they must start a cache line, or every reader of "
    "their neighbours pays for it"
);
static_assert(
    offsetof(PercounterControl, lane_error) / 128 != offsetof(PercounterControl, async_registered) / 128,
    "the supervisor's error word must not share a line with the counts lanes increment"
);
static_assert(offsetof(PercounterControl, async_completions_offset) == 192);
static_assert(offsetof(PercounterControl, calendar_sample_base) == 320);
static_assert(offsetof(PercounterControl, async_registered) == 384);
static_assert(offsetof(PercounterControl, cluster_count) % 128 == 0);
static_assert(offsetof(PercounterControl, dma_workspace) == PERCOUNTER_CONTROL_DMA_WORKSPACE_OFFSET);
static_assert(
    offsetof(PercounterControl, dma_workspace) + sizeof(PercounterControl::dma_workspace) <=
    offsetof(PercounterControl, cluster_count) + 64
);
static_assert(sizeof(PercounterControl) == 1152 && alignof(PercounterControl) == 128);
static_assert(offsetof(PercounterControl, kernel_failure) % 64 + sizeof(kernel_validation::Failure) <= 64);
static_assert(
    std::is_trivially_copyable_v<kernel_validation::Failure> && std::is_standard_layout_v<kernel_validation::Failure>
);
static_assert(std::is_trivially_copyable_v<PercounterControl> && std::is_standard_layout_v<PercounterControl>);

inline __aicore__ const __gm__ CalendarHeader *calendar_header_at(const __gm__ PercounterControl *control) {
    if (control->packet_calendar) return reinterpret_cast<const __gm__ CalendarHeader *>(control->packet_calendar);
    return reinterpret_cast<const __gm__ CalendarHeader *>(
        reinterpret_cast<const __gm__ uint8_t *>(control) + control->calendar_offset
    );
}

// Graph execution offsets are relative to GM even when the source lives in RTS.
inline __aicore__ __gm__ uint8_t *calendar_execution_at(__gm__ PercounterControl *control) {
    return reinterpret_cast<__gm__ uint8_t *>(control) + control->calendar_offset;
}

inline __aicore__ uint64_t calendar_capacity(const __gm__ PercounterControl *control) {
    if (control->packet_calendar && !control->graph_invocation_count) return control->packet_calendar_bytes;
    const auto offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarHeader) || offset > control->image_bytes) return 0;
    return control->image_bytes - offset;
}

}  // namespace simpler::percounter
