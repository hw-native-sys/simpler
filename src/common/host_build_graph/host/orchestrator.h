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
 * Orchestrator interface
 *
 * The Orchestrator is responsible for:
 * 1. Executing the orchestration function (Turing-complete control flow)
 * 2. Allocating intermediate buffers from the heap
 * 3. Submitting tasks via async InCore function calls
 * 4. Building the dependency graph using TensorMap
 * 5. Tracking scope nesting, which selects TensorMap or explicit dependencies
 *
 * The Orchestrator can run on either:
 * - Host CPU (lower latency for complex control, easier debugging)
 * - Device AI_CPU (lower latency for task submission)
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include "host_build_graph/host/calendar_contract.h"

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "host_build_graph/host/task_allocator.h"
#include "host_build_graph/host/indirect_tensor.h"
#include "host_build_graph/host/ready_queue_sizing.h"
#include "graph_cache.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/submit_types.h"
#include "host_build_graph/shared_memory.h"
#include "host_build_graph/host/tensormap.h"
#include "host_build_graph/types.h"

struct GraphHostState;

namespace simpler::hbg {
struct CalendarCostProfile;
}

// =============================================================================
// Orchestrator State
// =============================================================================

/**
 * Orchestrator state structure (private to Orchestrator)
 *
 * Contains all state needed for task graph construction and buffer management.
 *
 * host_build_graph runs the orchestrator on the host and ships the shared-memory
 * image it produces, so this whole object is host-only: it owns its scratch
 * arrays outright and no device code reads any of them. The host-only
 * OrchContext borrows it for one bind; neither object is part of the device image.
 */
// init() reconstructs this complete object in place; it cannot be a base subobject.
struct OrchestratorState final {
    // === SHARED MEMORY ACCESS ===
    SharedMemoryHeader *sm_header;

    // === TASK / HEAP ALLOCATION ===
    // hbg has one task table, so one allocator covers the whole graph.
    TaskAllocator task_allocator;
    ReadyQueuePopulations ready_queue_populations{};
    std::unique_ptr<uint32_t[]> fanin_seen_epoch;
    size_t fanin_seen_capacity{0};
    uint32_t fanin_seen_current_epoch{1};
    bool any_early_resolve{false};

    // === TENSOR MAP (Private) ===
    ChipTensorMap tensor_map;  // Producer lookup

    // === SCOPE STACK (Private) ===
    // Depth only. A scope decides whether a submit takes its fanin from TensorMap
    // discovery or from CoreTaskArgs::set_dependencies, and submit_task requires
    // one to be open; it bounds no task or buffer lifetime, so there is no
    // per-scope task list to walk at scope end.
    int32_t scope_stack_top{-1};  // Current top of stack (-1 = no scope open)
    int32_t manual_begin_depth{CHIP_MAX_SCOPE_DEPTH};

    // Total core counts set once at executor init; used for submit-time deadlock detection.
    int32_t total_cluster_count{0};  // AIC cores = MIX clusters
    int32_t total_aiv_count{0};      // AIV cores (= 2 × clusters on standard hardware)

    // === FATAL ERROR ===
    // The whole fatal state, in one field: the first code latched, or
    // SIMPLER_ERROR_NONE while the orchestration is healthy. First-writer-wins, so
    // it names the failure that started the cascade rather than the last symptom,
    // and the bind maps it onto the status the caller sees. A report that supplies
    // no code is latched as SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, which is what keeps
    // "is fatal" and "which code" from being two separately-settable things.
    //
    // Atomic because the reporters are not one thread. A recording worker reaches
    // report_fatal for everything the recording cannot answer locally with its
    // `unsupported` flag: every submit entry validates its arguments ahead of the
    // recording branch (submit_task, alloc_tensors), and the public rt_report_fatal
    // is callable from a Graph body too. Meanwhile the bind thread reads is_fatal()
    // at every entry. The CAS in orch_mark_fatal is what makes first-writer-wins
    // hold across those threads rather than only within one.
    std::atomic<int32_t> fatal_code{SIMPLER_ERROR_NONE};
    // Only the first reporter writes this. Bind reads it after graph_commit joins all recorders.
    bool application_fatal{false};

    // Hidden alloc tasks complete synchronously inside the orchestrator and
    // therefore bypass the executor's normal worker-completion counter path.
    // Full-arena makers copy this into their device RuntimeContext so the
    // AICPU executor can include it in shutdown/profiling progress totals.
    int64_t inline_completed_tasks{0};

    // Host-only, like everything else here.
    GraphHostState *graph_host_state{nullptr};
    std::vector<simpler::hbg::IndirectTensorUse> indirect_inputs;
    std::vector<int32_t> phase_anchors;
    std::vector<uint64_t> dump_extensions;
    bool calendar_supported{false};
    simpler::hbg::CalendarContract calendar;

    // === ARGUMENT POOLS (host-only) ===
    // Logical cursors include overflow blocks. A bind keeps output addresses
    // stable until the host has finished planning the whole run.
    bool wide_arguments{false};
    std::vector<sm_layout::ExpandedMirror> argument_blocks;
    std::byte *argument_tail{nullptr};
    size_t argument_remaining{0};

    bool claim_argument_regions(TaskPayload &payload, int32_t tensors, int32_t scalars);
    bool finalize_argument_mirror(sm_layout::ExpandedMirror &owned, void *&host_sm, uint64_t &bytes) const;
    int32_t *fanin_pool{nullptr};
    simpler::hbg::Tensor *tensor_pool{nullptr};
    uint64_t *scalar_pool{nullptr};
    int32_t fanin_pool_cursor{0};
    int32_t tensor_pool_cursor{0};
    int32_t scalar_pool_cursor{0};

    // === STATISTICS ===
#if SIMPLER_DFX
    int64_t tasks_submitted;
    int64_t buffers_allocated;
    int64_t bytes_allocated;
#endif

    bool is_fatal() const { return fatal_code.load(std::memory_order_acquire) != SIMPLER_ERROR_NONE; }

    bool in_manual_scope() const { return scope_stack_top >= manual_begin_depth; }

    // === Cold-path API (defined in orchestrator.cpp) ===

    // Reuse or allocate scratch arrays (fanin epoch table and tensor map)
    // and bind this orchestrator to one shared-memory mirror, GM heap and
    // scheduler. sm_base is the base of the mirror this orchestrator writes; it
    // is dereferenced, so a host-orch pass passes its host mirror rather than a
    // device address. `max_tasks` is the slot count that mirror is dimensioned
    // for — the worker's resolved ring_task_window — and the cap alloc() enforces.
    //
    // Returns false when an allocation fails; the caller then has no hazard map
    // and must not orchestrate.
    bool init(void *sm_base, void *gm_heap, uint64_t heap_size, uint64_t max_tasks);

    void report_fatal(int32_t error_code, const char *func, const char *fmt, ...);

    bool accept_core_signature(const CoreTaskArgs &args) {
        const auto t = args.tensor_count();
        const auto s = args.scalar_count();
        if (__builtin_expect(t <= MAX_TENSOR_ARGS && s <= MAX_SCALAR_ARGS, 1)) return true;
        if (wide_arguments && simpler::hbg::kernel_args_fit(t, s)) return true;
        report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__,
            "Core task requested tensors=%d scalars=%d, supported tensors=%d scalars=%d", t, s, MAX_TENSOR_ARGS,
            MAX_SCALAR_ARGS
        );
        return false;
    }

    /**
     * The same report, and whether this call is the one that latched the field.
     *
     * For a caller whose next decision depends on *whose* failure the run will be judged by — a
     * refused access that must not describe a run that had already failed for a reason of its own.
     * The answer comes from this call's own exchange: a load taken before it can be overtaken by
     * another reporter, and the latched code cannot stand in for it, since two reporters may
     * carry the same code.
     *
     * @return true when this report latched the field; false when an earlier one owns it, in which
     *         case this code is logged and dropped exactly as `report_fatal` would.
     */
    bool report_fatal_owned(int32_t error_code, const char *func, const char *fmt, ...);
    void begin_scope(ScopeMode mode = ScopeMode::AUTO);
    void end_scope();
    TaskOutputTensors submit_task_with_resource_deps(
        const MixedKernels &kernels, const CoreTaskArgs &args, const TaskId *predecessors, uint32_t count
    );
    TaskOutputTensors submit_task(const MixedKernels &mixed_kernels, const CoreTaskArgs &args);
    TaskOutputTensors submit_task(
        const MixedKernels &mixed_kernels, const CoreTaskArgs &args, const simpler::hbg::IndirectTensorInput *inputs,
        uint32_t count
    );
    TaskOutputTensors submit_dummy_task(const CoreTaskArgs &args);
    TaskOutputTensors alloc_tensors(const CoreTaskArgs &args);
    GraphScopeResult graph_begin(
        uint64_t graph_key, const GraphTaskArgs &args,
        const std::optional<simpler::hbg::GraphCalendarHint> &calendar_hint = {},
        simpler::hbg::ResourcePredecessors resources = {}
    );
    bool graph_prepare(void *recording_handle, const GraphTaskArgs &args);
    void graph_abort(void *recording_handle);
    bool graph_end();
    void graph_commit();
    // Bodies of the two above. Both have several early returns, so the phase
    // record that measures them wraps the call instead of every exit.
    GraphScopeResult graph_begin_inner(
        uint64_t graph_key, const GraphTaskArgs &args,
        const std::optional<simpler::hbg::GraphCalendarHint> &calendar_hint
    );
    void graph_commit_inner();
    void mark_done();
};

// Host-only storage owned by one reserved pipeline slot. Run state (fatal code,
// mirror pointers, graph recorders and cursors) is never retained in this holder.
// A bind exclusively borrows the arrays and returns them after recorder teardown.
struct OrchestrationScratch {
    ChipTensorMap tensor_map;
    std::unique_ptr<uint32_t[]> fanin_seen_epoch;
    size_t fanin_seen_capacity{0};
    uint32_t fanin_seen_current_epoch{0};

    void swap_storage(OrchestratorState &orch) noexcept {
        std::swap(tensor_map, orch.tensor_map);
        std::swap(fanin_seen_epoch, orch.fanin_seen_epoch);
        std::swap(fanin_seen_capacity, orch.fanin_seen_capacity);
        std::swap(fanin_seen_current_epoch, orch.fanin_seen_current_epoch);
    }
};

// task_allocator holds a pointer back to this object's own fatal_code, so relocating
// an OrchestratorState by value would leave the allocator latching into the source.
// The atomic member already makes both operations ill-formed; asserting it says so on
// purpose rather than leaving the self-reference resting on that side effect.
static_assert(
    !std::is_move_assignable_v<OrchestratorState> && !std::is_copy_assignable_v<OrchestratorState>,
    "OrchestratorState holds a pointer into itself (task_allocator's fatal_code); assigning one would retarget it"
);

// =============================================================================
// Orchestration Context
// =============================================================================

struct OrchOps;
class HostTensorAccessor;

/**
 * What one orchestration call runs against.
 *
 * Host-side only: the orchestration .so, the ops table it calls through, and the
 * orchestrator itself all run on the host, so none of this is uploaded to the
 * device and none of it may be reached from device code.
 *
 * The orchestration .so compiles against the ops-pointer partial definition in
 * orchestration_api.h, which must keep agreeing with the first member here
 * (C struct layout guarantee). The remaining members name host-only types the .so
 * has no link dependency on, which is why it sees only the prefix.
 */
struct OrchContext {
    // Kept first to match the .so's partial definition.
    const OrchOps *ops;

    // The orchestrator this call submits into. Host-owned, with non-trivial
    // scratch; outlives the call but not the bind that created it.
    OrchestratorState *orchestrator;

    // Explicit HOST/NONE tensor views registered for this call. Null when the
    // caller registered none, which makes get_tensor_data / set_tensor_data fail
    // closed rather than dereference one.
    HostTensorAccessor *tensor_access;
    bool retain_graph_config_id{false};
    uint64_t callable_content_hash{0};
    std::optional<uint64_t> *outer_calendar_hash{nullptr};
    simpler::hbg::CalendarCostProfile *calendar_costs{nullptr};
};

// The .so compiles against the ops-pointer partial definition in orchestration_api.h
// and reaches that member through it, so its offset is an ABI the compiler
// cannot otherwise see across the two translation units. The partial definition
// carries the same assertion.
static_assert(offsetof(OrchContext, ops) == 0, "OrchContext ops layout drift");

// =============================================================================
// Orchestrator Profiling Data
// =============================================================================

#if SIMPLER_ORCH_PROFILING
struct OrchProfilingData {
    uint64_t alloc_ns;  // Combined task slot + heap allocation
    uint64_t args_ns;
    uint64_t lookup_ns;
    uint64_t insert_ns;
    uint64_t fanin_ns;
    int64_t submit_count;
};

OrchProfilingData orchestrator_get_profiling();
#endif
