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
 * Runtime core interface
 *
 * This is the main header for the runtime.
 * It provides a unified API for task graph construction and execution.
 *
 * Key Features:
 * - Ring buffer based memory management (zero allocation overhead)
 * - Lazy invalidation TensorMap for dependency discovery
 * - Scope-based buffer lifecycle management
 * - Per-task spinlocks for concurrent fanout updates
 * - Orchestrator-Scheduler decoupling via shared memory
 *
 * Usage:
 *   1. Create runtime: RuntimeContext create methods
 *   2. Build task graph in orchestration function:
 *      - begin_scope() / end_scope()
 *      - submit_task()
 *   3. Mark orchestration complete: mark_done()
 *   4. Destroy runtime
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include "utils/device_arena.h"
#include "runtime_types.h"
#include "submit_types.h"
#include "shared_memory.h"
#include "ring_buffer.h"
#include "tensormap.h"
#include "scheduler/scheduler.h"
#include "orchestrator.h"
#include "aicore_completion_mailbox.h"

// =============================================================================
// Runtime Context
// =============================================================================

/**
 * Runtime execution mode
 */
enum RuntimeMode {
    MODE_EXECUTE = 0,    // Execute tasks on workers
    MODE_SIMULATE = 1,   // Simulate task execution with cycle counting
    MODE_GRAPH_ONLY = 2  // Build graph only, no execution
};

/**
 * Function-pointer ops table for runtime operations.
 *
 * The orchestration .so calls runtime functions through this table
 * (via orchestration_api.h inline wrappers), so it has zero link
 * dependencies on runtime .cpp files.
 */
typedef struct RuntimeContext RuntimeContext;  // forward declare for ops signatures

struct RuntimeOps {
    TaskOutputTensors (*submit_task)(RuntimeContext *rt, const MixedKernels &mixed_kernels, const CoreTaskArgs &args);
    void (*scope_begin)(RuntimeContext *rt);
    void (*scope_end)(RuntimeContext *rt);
    void (*orchestration_done)(RuntimeContext *rt);
    bool (*is_fatal)(RuntimeContext *rt);
    void (*report_fatal)(RuntimeContext *rt, int32_t error_code, const char *func, const char *fmt, ...);

    // Logging (populated by runtime, called by orchestration)
    void (*log_error)(const char *func, const char *fmt, ...);
    void (*log_warn)(const char *func, const char *fmt, ...);
    void (*log_timing)(const char *func, const char *fmt, ...);
    void (*log_info)(const char *func, const char *fmt, ...);
    void (*log_debug)(const char *func, const char *fmt, ...);

    // Cross-layer data access (orchestration reads/writes tensor values via runtime)
    // Placed after logging to avoid shifting hot-path field offsets.
    uint64_t (*get_tensor_data)(
        RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[],
        const simpler::tmr::TaskId *deps, uint32_t dep_count
    );
    void (*set_tensor_data)(
        RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[],
        uint64_t value, const simpler::tmr::TaskId *deps, uint32_t dep_count
    );
    TaskOutputTensors (*alloc_tensors)(RuntimeContext *rt, const CoreTaskArgs &args);
    TaskOutputTensors (*submit_dummy_task)(RuntimeContext *rt, const CoreTaskArgs &args);

    // This-run core geometry from runtime_finalize_after_wire: MIX clusters
    // (one AIC each) and standalone AIV cores.
    int32_t (*available_cluster_count)(RuntimeContext *rt);
    int32_t (*available_aiv_count)(RuntimeContext *rt);

    // Stash the call-site captured by ScopeGuard into the [ScopeStats]
    // collector. Always present in the struct to keep ops-table layout stable
    // across SIMPLER_DFX settings; set to nullptr at SIMPLER_DFX=0.
    void (*scope_set_site)(const char *file, int line);
};

/**
 * Sizing half of the runtime-arena layout: the capacities that *define* the
 * layout (the input to runtime_reserve_layout). Stable per (callable_id, ring
 * config); re-read at AICPU boot to reconstruct ring/heap/dep-pool capacities.
 */
struct ArenaSizingKey {
    uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH]{};
    uint64_t heap_sizes[CHIP_MAX_RING_DEPTH]{};
    int32_t dep_pool_capacities[CHIP_MAX_RING_DEPTH]{};
};

/**
 * Offset half of the runtime-arena layout: every sub-region offset
 * (sm_handle wrapper / orchestrator / scheduler / runtime header / AICore
 * mailbox) plus the committed arena byte size. The *output* of
 * runtime_reserve_layout; consumed by runtime_init_data_from_layout and
 * runtime_wire_arena_pointers (the AICPU re-wires arena-internal pointers
 * from these after rtMemcpy).
 */
struct ArenaOffsets {
    size_t off_sm_handle{0};
    OrchestratorLayout orch;
    SchedulerLayout sched;
    size_t off_runtime{0};
    size_t off_mailbox{0};

    // Total arena byte size post-commit. Used by host to size the prebuilt
    // image buffer and as the rtMemcpy length.
    size_t arena_size{0};
};

/**
 * Layout descriptor for the prebuilt runtime arena. Two named halves with
 * distinct lifetimes/semantics: `sizing` is the layout-defining input
 * (capacities + scheduler timeout), `offsets` is the computed sub-region
 * offsets + arena size. Produced once on the host by runtime_reserve_layout();
 * consumed by runtime_init_data_from_layout and runtime_wire_arena_pointers.
 */
struct RuntimeArenaLayout {
    ArenaSizingKey sizing;
    ArenaOffsets offsets;
    PreparedRunLayout prepared;
};

// The recovery recipe is immutable across invocations, outside RuntimeContext
// and all mutable pool ranges. Only the ready cache line is device-written.
struct alignas(CHIP_ALIGN_SIZE) RuntimeArenaBootstrap {
    RuntimeArenaLayout layout;
    uint64_t gm_heap_addr;
    alignas(CHIP_ALIGN_SIZE) uint32_t ready;

    bool begin() {
        const bool was_ready = ready == 1;
        ready = 0;
        return was_ready;
    }
    void complete(bool success) { ready = success ? 1 : 0; }
};
static_assert(std::is_trivially_copyable_v<RuntimeArenaBootstrap> && std::is_standard_layout_v<RuntimeArenaBootstrap>);

inline RuntimeArenaBootstrap *runtime_arena_bootstrap(void *base, size_t runtime_offset) {
    return reinterpret_cast<RuntimeArenaBootstrap *>(
        static_cast<char *>(base) + runtime_offset - sizeof(RuntimeArenaBootstrap)
    );
}

/**
 * Runtime context
 *
 * Contains all state for orchestration and scheduling.
 * In simulated mode, runs in single process with shared address space.
 */
struct RuntimeContext {
    // Ops table (first field — used by orchestration .so via function pointers)
    const RuntimeOps *ops;
    ScopeMode pending_scope_mode;

    // Components
    SharedMemoryHandle *sm_handle;
    OrchestratorState orchestrator;
    SchedulerState scheduler;
    AICoreCompletionMailbox *aicore_mailbox;

    // GM Heap for output buffers
    void *gm_heap;
    uint64_t gm_heap_size;
    bool gm_heap_owned;  // True if we allocated it

    // Mode
    RuntimeMode mode;

    // Statistics
    int64_t total_cycles;

    // Prebuilt-arena fast path metadata. Carries every offset
    // wire_arena_pointers needs at AICPU boot so the AICPU can reconstruct
    // all arena-internal pointer fields without re-running init_data. The
    // device base of the runtime arena travels separately on the host-side
    // Runtime (Runtime::prebuilt_arena_base_), since the AICPU needs it
    // *before* dereferencing this image. Populated on host by
    // runtime_init_data_from_layout + runtime_wire_arena_pointers; read by
    // aicpu_executor.cpp.
    RuntimeArenaLayout prebuilt_layout;
};

// =============================================================================
// Runtime Lifecycle API
// =============================================================================

/**
 * Phase 1 — declare every sub-region (sm_handle wrapper, orchestrator /
 * scheduler / tensor_map / mailbox / RuntimeContext header) on the supplied
 * arena. Pure arithmetic; does not touch device memory and may run on host.
 * Returns the layout descriptor; caller commits/attaches the arena before
 * Phase 2/3.
 */
RuntimeArenaLayout runtime_reserve_layout(
    DeviceArena &arena, uint64_t task_window_size, int32_t dep_pool_capacity = CHIP_DEP_LIST_POOL_SIZE
);
RuntimeArenaLayout runtime_reserve_layout(
    DeviceArena &arena, const uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH],
    const uint64_t heap_sizes[CHIP_MAX_RING_DEPTH], const int32_t dep_pool_capacities[CHIP_MAX_RING_DEPTH]
);

/**
 * Phase 2 — write the data half of the runtime arena: standalone fields,
 * memset'd arena regions, sub-structure initializers, and SM-side device
 * pointers. The arena must already be committed (or attached); writes go
 * into arena.base() + sub-region offsets.
 *
 * `sm_dev_base` / `gm_heap_dev_base` are device addresses; we only store
 * them (never dereference). Safe to run on a host arena that owns a host
 * mirror of the runtime image — the resulting buffer is rtMemcpy-ready.
 *
 * Returns the RuntimeContext* that sits at layout.off_runtime within the arena.
 * Caller must follow up with runtime_wire_arena_pointers; rt->ops and the
 * AICore-side count fields are left untouched and must be filled by the
 * AICPU at boot.
 */
RuntimeContext *runtime_init_data_from_layout(
    DeviceArena &arena, const RuntimeArenaLayout &layout, RuntimeMode mode, void *sm_dev_base, uint64_t sm_size,
    void *gm_heap_dev_base, uint64_t heap_size
);
RuntimeContext *runtime_init_data_from_layout(
    DeviceArena &arena, const RuntimeArenaLayout &layout, RuntimeMode mode, void *sm_dev_base, uint64_t sm_size,
    void *gm_heap_dev_base, const uint64_t heap_sizes[CHIP_MAX_RING_DEPTH]
);

/**
 * Phase 3 — wire every arena-internal pointer field (rt->sm_handle,
 * rt->aicore_mailbox, orchestrator.{scope_tasks, scope_begins, scheduler,
 * tensor_map.*, rings[].fanin_pool.base}, scheduler.{ready_queues, dep_pool})
 * so each holds arena.base() + offset. Idempotent — runs on
 * both host (writing host-mirror addresses) and AICPU (writing device
 * addresses) sides.
 */
// Rebuild mutable arena state using the stable host-provided recipe. The
// caller owns the arena exclusively and has already cleared readiness.
RuntimeContext *runtime_rebuild_prebuilt_arena(DeviceArena &arena, const RuntimeArenaBootstrap &bootstrap, void *sm);

void runtime_wire_arena_pointers(DeviceArena &arena, const RuntimeArenaLayout &layout, RuntimeContext *rt);
bool runtime_reset_for_reuse(DeviceArena &arena, const RuntimeArenaLayout &layout, RuntimeContext *rt);
// Requires a Host-validated prepared layout matching this image's sizing.
bool runtime_reset_for_reuse_prepared(const RuntimeArenaLayout &layout, RuntimeContext *rt);
bool build_prepared_run_layout(const ArenaSizingKey &sizing, PreparedRunLayout &out);

/**
 * AICPU-only Phase 4 — fill in the few fields the host could not know at
 * prebuilt-image build time: the ops table (s_runtime_ops is a device-side
 * file-local global, host cannot resolve its device address) and the
 * orchestrator's core counts (depend on the executor's scheduler context).
 * Call once per boot after runtime_wire_arena_pointers.
 */
void runtime_finalize_after_wire(RuntimeContext *rt, int32_t aic_count, int32_t aiv_count);

/**
 * Destroy runtime. With the prebuilt-arena fast path the arena buffer is
 * pooled across runs by DeviceRunner, so we never call arena.release()
 * here — the destructor only forgets sub-structure pointers (idempotent
 * cleanup).
 */
void runtime_destroy(RuntimeContext *rt, DeviceArena &arena);

/**
 * Set execution mode
 */
void runtime_set_mode(RuntimeContext *rt, RuntimeMode mode);

// =============================================================================
// Orchestration API (called by orchestration function)
// =============================================================================

/**
 * Begin a new scope
 *
 * All tasks submitted within this scope will have their lifetime
 * bounded by the scope. When scope_end() is called, the scope
 * releases its reference to all enclosed tasks.
 */
void rt_scope_begin(RuntimeContext *rt);

/**
 * End current scope
 *
 * Releases scope reference for all tasks submitted since scope_begin().
 * Tasks whose refcount reaches zero will have their buffers released.
 */
void rt_scope_end(RuntimeContext *rt);

/**
 * Mark orchestration as complete
 *
 * Signals that no more tasks will be submitted.
 */
void rt_orchestration_done(RuntimeContext *rt);

/**
 * Enter fatal state explicitly from orchestration.
 */
void rt_report_fatal(RuntimeContext *rt, int32_t error_code, const char *func, const char *fmt, ...);

/**
 * Cross-layer data access: read after the creator, TensorMap producers and declared tasks complete.
 * See get_tensor_data in orchestration_api.h for dependency validation and overloads.
 */
uint64_t get_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[],
    const simpler::tmr::TaskId *deps, uint32_t dep_count
);

inline uint64_t
get_tensor_data(RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[]) {
    return get_tensor_data(rt, tensor, ndims, indices, nullptr, 0);
}

inline uint64_t get_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[],
    simpler::tmr::TaskId dep
) {
    return get_tensor_data(rt, tensor, ndims, indices, &dep, 1);
}

/**
 * Cross-layer data access: write a value to a tensor at given indices.
 * Waits for producer completion (WAW) and all consumers (WAR) via TensorMap.
 * See set_tensor_data in orchestration_api.h for full documentation.
 */
void set_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[], uint64_t value,
    const simpler::tmr::TaskId *deps, uint32_t dep_count
);

inline void set_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[], uint64_t value
) {
    set_tensor_data(rt, tensor, ndims, indices, value, nullptr, 0);
}

inline void set_tensor_data(
    RuntimeContext *rt, const simpler::tmr::Tensor &tensor, uint32_t ndims, const uint32_t indices[], uint64_t value,
    simpler::tmr::TaskId dep
) {
    set_tensor_data(rt, tensor, ndims, indices, value, &dep, 1);
}

/**
 * Slim config struct exported by orchestration .so via aicpu_orchestration_config().
 * Shared definition with orchestration_api.h (same layout, guarded).
 */
#ifndef ORCHESTRATION_CONFIG_DEFINED
#define ORCHESTRATION_CONFIG_DEFINED
struct OrchestrationConfig {
    int expected_arg_count;
};
#endif
