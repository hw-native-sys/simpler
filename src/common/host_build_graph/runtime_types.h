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
 * host_build_graph core type definitions
 *
 * This header defines all fundamental types used by the host_build_graph runtime:
 * - Configuration constants
 * - Worker types and task states
 * - simpler::hbg::Tensor regions and task parameters
 * - Task descriptors with fanin/fanout tracking
 * - Dependency list entries
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <type_traits>

#include "assert_compat.h"
// Defines SIMPLER_DFX and the SIMPLER_*_PROFILING levels the conditionals in this
// header test, so it has to precede them rather than sit inside one: an #if on an
// undefined macro evaluates to 0, and a profiling block guarded that way would
// switch itself off and report nothing. A macro named only in a preprocessor
// condition is not a reference an include-cleaner can see, so this include reads
// as unused to those tools.
#include "profiling_config.h"
#include "host_build_graph/constants.h"
// NOTE (host_build_graph divergence from tensormap_and_ringbuffer): the
// dispatch_payload.h include is intentionally dropped here. This header is
// reached by a path-qualified include, and dispatch_payload.h uses #pragma once
// (path-keyed), so leaving it in double-defines DispatchPayload against
// tensormap_and_ringbuffer's copy inside the shared host-dispatcher TU.
// runtime_types.h never references DispatchPayload itself; the consumers that
// need it include dispatch_payload.h directly.
#include "common/args_dump_task_metadata.h"
#include "host_build_graph/self_relative_ptr.h"
#include "host_build_graph/submit_types.h"
#include "host_build_graph/task_id.h"
#include "host_build_graph/types.h"

// Spin-wait hint for AICPU threads.  On real hardware the AICPU has dedicated
// ARM A55 cores — no OS yield is needed, so the hint is a no-op.  In simulation
// all threads share host CPU cores, so we yield to prevent starvation.
// This header is also compiled into the Host .so (for struct definitions only),
// where the hint is never called — the fallback no-op keeps Host builds clean.
#if __has_include("spin_hint.h")
#include "spin_hint.h"
#else
#define SPIN_WAIT_HINT() ((void)0)
#endif

#if SIMPLER_ORCH_PROFILING || SIMPLER_SCHED_PROFILING
#include "aicpu/device_time.h"
#endif

// =============================================================================
// Configuration Constants
// =============================================================================

// Task management
//
// The task table is a flat array of slots, indexed directly by local task id:
// ids start at 0, are never recycled, and alloc() caps them at the table's size,
// so there is no wrap and no slot mask. The size need not be a power of two —
// no slot lookup masks with it. It is bounded above by
// TaskId::GLOBAL_TASK_MAX_NUM, which is the width of the parent field a
// sub-task's id carries its modular task's local id in.
//
// Worker initialization can override this default via runtime_env.ring_task_window[0].
// The host mirror is allocated at the configured size and committed
// by first touch, so a run pays only for the slots and argument-pool bytes it
// actually writes. Raising it costs virtual address space, bounded by the int32
// reach of a payload's self-relative region deltas (checked in
// SharedMemoryHandle::init).
#define CHIP_DEFAULT_GRAPH_TASKS 16384

// HBG builds a whole graph on the host and executes it without reclaiming
// inner scopes. It uses slot 0 for task capacity and, on A2/A3 and A5, heap
// capacity. WSE sizes its heap after orchestration. HBG has no dependency pool.

// Memory pools (total = value)
#define CHIP_TENSORMAP_POOL_SIZE (65536)  // TensorMap entry pool
#define CHIP_TENSORMAP_NUM_BUCKETS 4096   // Power of 2 for fast hash (4096×8B=32KB fits L1)

// Two address classes coexist during orchestration: real device addresses, which
// stay below HEAP_VIRTUAL_BASE since Ascend VA is 48-bit and the asserts in the
// host's bind path hold caller-owned ones there, and the graph heap, which spans
// MAX_HEAP_CAPACITY bytes from HEAP_VIRTUAL_BASE.
//
// "Graph heap" here is the output heap of THIS orchestration's task DAG. It
// exists on every bind, whether or not the bind holds a Graph task, and it is
// addressed virtually only because the device region is committed after
// orchestration, from the byte count orchestration turned out to need. It is a
// different mechanism from the recording address space a Graph (the
// rt_submit_graph feature) builds its body in, which is a per-recording space
// starting at GRAPH_RECORD_BASE and never leaves the host.
//
// Base of the window the graph heap is allocated out of during orchestration.
// compact_live_image rewrites an address in this window to the real device base
// before the image travels. Nothing dereferences one.
inline constexpr uint64_t HEAP_VIRTUAL_BASE = 1ULL << 62;

// Upper bound on a graph heap, simulated or real. A recording's address space
// mirrors the heap a replay will need, so the same bound governs both: a graph
// too large to commit fails at the recording cursor instead of wrapping. Stays
// well below HEAP_VIRTUAL_BASE so the graph-heap window it also sizes cannot
// reach the recording space.
inline constexpr uint64_t MAX_HEAP_CAPACITY = 1ULL << 60;

// Base of a recording's own address space. A recording hands out positions in
// this space rather than any address the caller owns: the formal parameters take
// one each, and a sub-task's packed outputs follow them. It is non-zero so
// that no recorded object sits at address 0, which a task slot uses as its "has
// no packed output" sentinel, and PACKED_OUTPUT_ALIGN specifically because that
// is the finest granularity any recorded address takes, so a recorded address
// keeps the alignment the real one had.
//
// Nothing in this space reaches a Graph: a parameter's recorded address is
// dropped when the image is packed, and a body tensor's is stored relative to the
// output region, so an image is readable knowing only the heap it binds to.
inline constexpr uint64_t GRAPH_RECORD_BASE = PACKED_OUTPUT_ALIGN;

// Scope management
#define CHIP_MAX_SCOPE_DEPTH 64  // Maximum nesting depth

// Per-queue arena reservation ceiling. Bind configures each queue to the next
// power of two covering the tasks that can reach it and rejects a larger graph.
// Whole-model predicated graphs may route tens of thousands of compute tasks
// through the dummy queue. Actual reservations still follow each population.
inline constexpr uint64_t READY_QUEUE_CAPACITY_LIMIT = 131072;

// Cross-thread early-dispatch work queue (power of two)
#define CHIP_EARLY_DISPATCH_QUEUE_SIZE 64

// Fanin storage
#define CHIP_FANIN_INLINE_CAP 64

// Polling-scheduler fanin cap. The polling model stores producer dependencies as
// flat position-independent local-id integers in the fanin pool (no dep-pool
// spill), so a task's fanin degree is hard-capped here. Must cover the worst-case
// fanin of any workload (paged_attention is the densest).
#define CHIP_MAX_FANIN 128

// Alignment of every per-task region inside an argument pool. Each region starts
// and ends on a cache line so TaskPayload::init's round-up scalar memcpy stays
// inside the task's own region — see its comment. simpler::hbg::Tensor is already 2 cache
// lines, so only the fanin and scalar regions need the round-up.
inline constexpr int32_t ARG_POOL_ALIGN = 64;

// Dependency-degree diagnostic: warn once when a task's fanin or a producer's
// fanout first exceeds this degree, so dense dependency graphs surface without
// flooding the AICPU hot-path device log.
#define CHIP_DEP_DEGREE_WARN_THRESHOLD 16

// =============================================================================
// Task States
// =============================================================================

/**
 * Task state enumeration
 *
 * State transitions (strictly linear, values ordered so readers can use
 * ordered comparisons: `>= CHIP_TASK_PUBLISHED` asks "every block placed?",
 * `>= CHIP_TASK_COMPLETED` asks "every subtask finished?"):
 *   PENDING -> PUBLISHED -> COMPLETED
 *
 * The task stays in PENDING from submit through "ready in queue" and "running
 * on a worker": readiness comes from the producers' completion state, and
 * running-vs-idle from the per-core running_slot_state -- neither from this
 * field. Which completion state carries readiness depends on the task's id
 * space; see ChipTaskSlotState below.
 *
 * Conditions:
 *   PENDING->PUBLISHED:   every logical block's payload + MMIO token is
 *                         written (placement, not launch). Only the SM
 *                         task_states byte of an ED_FLAG_TRACKED task takes
 *                         this value; the slot-resident mirror never does.
 *   ->COMPLETED:          all subtasks finish (set by scheduler) or task is a
 *                         hidden alloc completed inline by the orchestrator.
 *                         Completion implies publication (a finished task
 *                         occupies no cores), so COMPLETED > PUBLISHED.
 *
 * COMPLETED is terminal: no slot is recycled before the run ends, so nothing
 * advances a task past it.
 */
typedef enum : uint8_t {
    CHIP_TASK_PENDING = 0,    // Submitted; awaiting fanin, queued, or dispatched
    CHIP_TASK_PUBLISHED = 1,  // Every logical block placed on a core (tracked producers only)
    CHIP_TASK_COMPLETED = 2   // Execution finished, output may still be in use
} ChipTaskState;

/**
 * Result of a unified task allocation.
 *
 * There is no separate slot: a task id indexes the task table directly.
 */
struct TaskAllocResult {
    int32_t task_id;    // Task id, which is also its task-table index
    void *packed_base;  // Heap allocation result (nullptr if failure)
    void *packed_end;   // packed_base + aligned output_size

    bool failed() const { return task_id < 0; }
};

/**
 * What a task is, independent of where it belongs.
 *
 * KERNEL and DUMMY are leaves: KERNEL dispatches to cores, DUMMY carries only
 * dependencies. GRAPH is a container — a shell that expands into its own body of
 * tasks and completes when they all have.
 *
 * Membership is not a kind: a task inside a Graph body is an ordinary KERNEL or
 * DUMMY, and `graph_context` names the Graph it belongs to.
 */
enum class TaskKind : uint8_t {
    KERNEL = 0,
    DUMMY = 1,
    GRAPH = 2,
};

struct OutputLayout {
    // Only OUTPUT positions are written and read. Avoid clearing two full
    // arrays for every submission, including tasks without created outputs.
    uint64_t offsets[MAX_TENSOR_ARGS];
    uint64_t buffer_sizes[MAX_TENSOR_ARGS];
    uint64_t total_output_size = 0;
};

// =============================================================================
// Dependency List Entry
// =============================================================================

struct ChipTaskSlotState;  // Forward declaration (defined below)
struct TaskPayload;        // Forward declaration (defined below)

// =============================================================================
// Task Descriptor
// =============================================================================

/**
 * Task descriptor structure (shared memory)
 *
 * Stored in the TaskDescriptor table in shared memory.
 * Contains static identification and buffer pointers only.
 * Dynamic scheduling state (fanin/fanout/wake list) is in ChipTaskSlotState.
 *
 * Fields set by Orchestrator at submission, read by Scheduler for dispatch.
 */
struct alignas(64) TaskDescriptor {
    // Task identity. See src/common/host_build_graph/task_id.h: the
    // upper 32 bits are this runtime's id space, not a ring index.
    TaskId task_id;

    // Per-slot kernel IDs (INVALID_KERNEL_ID = inactive)
    int32_t kernel_id[SUBTASK_SLOT_COUNT];

    // Packed output buffer (all outputs packed into single contiguous buffer)
    void *packed_buffer_base;  // Start of packed buffer in GM Heap
    void *packed_buffer_end;   // End of packed buffer (for heap reclamation)

    // Where this task's recorded Graph image starts inside the run's launch
    // Graph section, for a GRAPH task; 0 for every other kind. An offset
    // rather than an address because the section is the AICPU launch argument
    // package each reading thread receives its own copy of, so no address in it
    // is shared. Carved out of the pad below, so the descriptor's size and
    // `packed_buffer_base` offset are unchanged.
    uint32_t graph_image_offset;

    // Calendar Graphs keep execution storage separate from their packed outputs.
    uint64_t graph_execution_address;
    uint64_t graph_execution_bytes;

    // This task's other two records, defined below once ChipTaskStorage is complete.
    ChipTaskSlotState &to_slot();
    const ChipTaskSlotState &to_slot() const;
    TaskPayload &to_payload();
    const TaskPayload &to_payload() const;
};

// A 4-byte alignment pad follows kernel_id[3]; the scheduler and shared-memory
// ABI depend on the descriptor size and packed_buffer_base offset staying fixed.
static_assert(sizeof(TaskDescriptor) == 64, "TaskDescriptor size is part of the shared-memory ABI");
static_assert(offsetof(TaskDescriptor, packed_buffer_base) == 24, "packed_buffer_base offset must be unchanged");
static_assert(
    std::is_trivially_copyable_v<TaskDescriptor> && std::is_standard_layout_v<TaskDescriptor>,
    "TaskDescriptor crosses to the device by memcpy"
);

// =============================================================================
// Per-Slot Scheduling State
// =============================================================================

/**
 * Task payload data (cold path - only accessed during orchestration and dispatch)
 *
 * Layout: metadata + inline fanin packed in the first 9 cache lines, followed
 * by bulk tensor and scalar data. Fanin is always inline: it is hard-capped at
 * CHIP_MAX_FANIN and there is no spill pool.
 */
inline constexpr uint8_t ED_FLAG_CANDIDATE = simpler::hbg::recorded_dispatch::candidate;
inline constexpr uint8_t ED_FLAG_TRACKED = simpler::hbg::recorded_dispatch::tracked;
// Per-invocation outer Graph hint; never part of a recorded sub-task verdict.
inline constexpr uint8_t ED_FLAG_GRAPH_PRESTAGE = 1u << 2;
inline constexpr uint8_t ED_FLAG_GRAPH_FRONTIER = simpler::hbg::recorded_dispatch::frontier;
inline constexpr uint8_t ED_FLAG_GRAPH_PRESTAGE_PRODUCER = 1u << 4;

// Publish-list drain batch bound: waiters one Phase 4b pass rescans before
// the remainder goes back to the pending-drain queue, so one huge-fanout
// producer cannot make a single idle pass long-tailed.
inline constexpr int32_t ED_PUBLISH_DRAIN_BATCH_MAX = 32;

// Early-dispatch claim states for TaskPayload::early_dispatch_state.
enum EarlyDispatchState : uint8_t {
    EARLY_DISPATCH_NONE = 0,       // not pre-staged
    EARLY_DISPATCH_STAGING = 1,    // Hook 1 claimed it; staging in progress
    EARLY_DISPATCH_STAGED = 2,     // reserved
    EARLY_DISPATCH_DISPATCHED = 3  // producers released; staged blocks may still be gated
};

enum EarlyDispatchLaunchState : uint8_t {
    EARLY_DISPATCH_LAUNCH_NONE = 0,
    EARLY_DISPATCH_LAUNCH_RINGING = 1,
    EARLY_DISPATCH_LAUNCH_COMPLETE = 2,
};

enum EarlySyncDrainState : uint8_t {
    EARLY_SYNC_DRAIN_NONE = 0,
    EARLY_SYNC_DRAIN_OWNER = 1 << 0,
    EARLY_SYNC_DRAIN_ARMED = 1 << 1,
    EARLY_SYNC_DRAIN_READY = 1 << 2,
    EARLY_SYNC_DRAIN_COMPLETE = 1 << 3,
};

// A pre-staged consumer occupies one core per gated subtask block. WHICH cores
// it occupies is recorded as a bitmask (staged_core_mask, 1 bit per global
// core_id); the completion-path release iterates the set bits and rings each
// core's doorbell from the scheduler's per-core doorbell table. Bounded by the
// chip's core count (RUNTIME_MAX_WORKER; no two-level pre-dispatch means
// gated cores in flight <= core count), NOT by block_num — so a wide SPMD
// consumer can pre-stage all its idle cores. Two words cover every
// architecture's core count, which scheduler_dispatch.cpp static_asserts.
inline constexpr int EARLY_DISPATCH_CORE_MASK_WORDS = 2;

struct TaskPayload {
    // === Cache line 0 (64B) — the dispatch path's own line ===
    // sizeof is independent of CHIP_MAX_FANIN / MAX_TENSOR_ARGS / MAX_SCALAR_ARGS:
    // widening a cap costs pool bytes for the tasks that need them, not a control
    // block on every task.
    int32_t tensor_count{0};
    int32_t scalar_count{0};
    int32_t fanin_count{0};  // Producer dependency count (raw, no +1 redundance)

    // This task's three argument regions, each in a pool outside this struct and
    // named by a delta from the naming field's own address. A delta holds only for
    // the layout it was taken in, so every one is bound twice on the host: against
    // the mirror when the slot is claimed, and against the image in
    // compact_live_image, which re-pitches the segments.
    //
    // fanin holds flat position-independent producer local task ids. A producer is
    // named by its local id alone, so no per-edge indirection is stored. Scanned by
    // classify_fanin_state against the shared-memory task_states. Hard-capped at
    // CHIP_MAX_FANIN (no dep-pool spill). Unbound on a sub-task, whose
    // dependencies live in the Graph's fanin CSR instead.
    simpler::hbg::SelfRelativePtr<simpler::hbg::Tensor> tensors;
    simpler::hbg::SelfRelativePtr<uint64_t> scalars;
    simpler::hbg::SelfRelativePtr<int32_t> fanin;
    // On a launch-backed task, resolve all three deltas in the immutable RTS
    // record that travels with the pools. Its distance from this slot is unbounded.
    const TaskPayload *image_arguments{nullptr};

    // The A2/A3 scheduler reads entries resolved at bind time. Nonzero offsets
    // name Graph child bindings or a selected dump signature relative to this
    // payload in the launch image. The fields occupy the rest of line zero.
    uint64_t kernel_entries[SUBTASK_SLOT_COUNT]{};
    uint32_t graph_bindings_offset{0};
    uint32_t dump_signature_offset{0};

    // === Cache line 1 — early-dispatch metadata (AICPU-side only) ===
    // Ordered by descending alignment (8B mask, 4B fanin, then 2B/1B counters and
    // flags) so the block packs with no internal padding. On its own line rather
    // than line 0: these atomics are written during staging while line 0's counts
    // and region deltas are read by build_payload at dispatch, so sharing a line
    // would false-share.
    //
    // Bitmask of global core_ids this consumer is pre-staged (gated) on. Concurrent
    // stagers publish bits with atomic fetch_or. A regular consumer destructively
    // splits them between release and late-stager owners; a sync_start cohort keeps
    // the completed mask stable for its single launch owner, whether staging is local
    // or uses the global drain fallback.
    alignas(64) std::atomic<uint64_t> staged_core_mask[EARLY_DISPATCH_CORE_MASK_WORDS]{};
    // Number of logical blocks whose payloads and MMIO tokens are published.
    // Claimed-but-unpublished blocks do not make a producer launch-visible. Its
    // seq_cst updates pair with early_dispatch_state to avoid losing the final
    // publish vs. release wakeup for a pre-staged producer.
    std::atomic<int16_t> published_block_count{0};
    // Lock-free claim state shared by the stagers (Hook 1, possibly several AICPU
    // threads concurrently) and the completion-path release: 0=NONE, 1=STAGING,
    // 3=DISPATCHED (2=STAGED is unused now). STAGING is the STABLE gated state —
    // many threads stage blocks concurrently while it holds, each claiming a block
    // via the atomic next_block_idx and OR-ing its cores into staged_core_mask.
    // Release does STAGING->DISPATCHED. For a regular consumer it claims the current
    // mask and a late stager rings only its remaining bits. A sync_start consumer
    // preserves the mask for rendezvous counting and its single launch pass.
    std::atomic<uint8_t> early_dispatch_state{0};
    // The launch owner publishes COMPLETE only after all owned doorbells are
    // visible, keeping fanout private until every gated block has launched.
    std::atomic<uint8_t> early_dispatch_launch_state{EARLY_DISPATCH_LAUNCH_NONE};
    // sync_start early-dispatch rendezvous: count of this task's gated CORES currently
    // occupying a RUNNING slot (staged directly to an idle core, or promoted from a
    // gated pending slot). Counted per-core (not per-block) so it is shape-agnostic: a
    // MIX block spans a cluster whose cores promote independently. A sync_start task's
    // doorbells are rung only once this reaches popcount(staged_core_mask) AND the
    // producer released, so all cores launch atomically. Unused (0) for non-sync_start.
    std::atomic<int16_t> running_slot_count{0};
    // Ownership handshake between the early sync queue and final ready routing.
    // A successful OWNER persists through ARMED and COMPLETE until payload
    // reinitialization. READY records that producer release observed OWNER;
    // only cancellation clears OWNER during the current task lifetime.
    std::atomic<uint8_t> early_sync_drain_state{EARLY_SYNC_DRAIN_NONE};
    // === Cache line 2 — dispatch predicate + dump metadata (AICPU-only) ===
    // AICore never reads either — args are materialized from line 0's counts and
    // region deltas. Resolved at submit; evaluated by the scheduler at dispatch.
    alignas(64) DispatchPredicate predicate;
    ArgsDumpTaskMetadata dump_metadata;
    uint32_t dump_source_offset{0};  // Selection data relative to the source mirror, zero for inline metadata.

    // --- Argument region access ---
    // Each accessor resolves its delta once and hands back the region's first
    // element, so a caller indexes the region directly. Deliberately no per-element
    // accessor: one inside a loop would re-resolve the delta on every iteration, and
    // a store through an unrelated pointer in the loop body is enough to stop the
    // compiler hoisting that load — build_payload's args[] writes are exactly that.
    const TaskPayload &argument_source() const { return image_arguments == nullptr ? *this : *image_arguments; }
    simpler::hbg::Tensor *tensor_data() { return argument_source().tensors.get(); }
    const simpler::hbg::Tensor *tensor_data() const { return argument_source().tensors.get(); }
    uint64_t *scalar_data() { return argument_source().scalars.get(); }
    const uint64_t *scalar_data() const { return argument_source().scalars.get(); }
    int32_t *fanin_data() { return argument_source().fanin.get(); }
    const int32_t *fanin_data() const { return argument_source().fanin.get(); }

    /**
     * Point this payload's three argument regions at pool-resident storage. Must run
     * before prefetch() and init(), which dereference them.
     *
     * A sub-task passes nullptr for fanin: its dependencies come from the
     * Graph's CSR, so the region does not exist and fanin_count stays 0.
     */
    void bind_regions(simpler::hbg::Tensor *tensor_region, uint64_t *scalar_region, int32_t *fanin_region) {
        image_arguments = nullptr;
        tensors.set(tensor_region);
        scalars.set(scalar_region);
        fanin.set(fanin_region);
    }

    /**
     * Prefetch (for write) the regions init() is about to fill so the stores land
     * in warm cache. tensor_count/scalar_count come from the Arg — the payload's
     * own counts are not set until init(). A member fn lowers to the same prefetch
     * instructions as a free function (`this` is just a register), no cache impact.
     */
    void prefetch(int32_t tensor_count, int32_t scalar_count) const {
        const simpler::hbg::Tensor *t = tensor_data();
        for (int32_t i = 0; i < tensor_count; i++) {
            __builtin_prefetch(&t[i], 1, 3);
            __builtin_prefetch(reinterpret_cast<const char *>(&t[i]) + 64, 1, 3);
        }
        const uint64_t *s = scalar_data();
        for (int32_t i = 0; i < scalar_count; i += 8) {
            __builtin_prefetch(&s[i], 1, 3);
        }
        __builtin_prefetch(this, 1, 3);
        __builtin_prefetch(reinterpret_cast<const char *>(this) + 64, 1, 3);
        __builtin_prefetch(reinterpret_cast<const char *>(this) + 128, 1, 3);
    }

    /**
     * Initialize payload: copy tensors, store scalars.
     *
     * For each param slot, the tensor source is determined by TensorArgType:
     * - OUTPUT -> use materialized_outputs.output_ptr(out_idx++)
     * - INPUT / INOUT -> use refs[i].tensor
     *
     * @param args                Task arguments (tensors + scalars)
     * @param result  Materialized output tensors (from TensorCreateInfo path)
     */
    void init(
        const CoreTaskArgs &args, TaskOutputTensors &result, TaskAllocResult &alloc_result, const OutputLayout &layout
    ) {
        tensor_count = args.tensor_count();
        scalar_count = args.scalar_count();

        // bind_regions must already have run: an unbound region reads back as null and
        // the stores below would go through it. A count of zero needs no region, so a
        // task with neither argument kind may leave both unbound.
        debug_assert(args.tensor_count() == 0 || tensor_data() != nullptr);
        debug_assert(args.scalar_count() == 0 || scalar_data() != nullptr);

        simpler::hbg::Tensor *dst = tensor_data();
        for (int32_t i = 0; i < args.tensor_count(); i++) {
            if (args.tag(i) != TensorArgType::OUTPUT) {
                dst[i].copy(args.tensor(i).ref());
            } else {
                init_tensor_from_create_info(
                    dst[i], args.tensor(i).create_info(),
                    reinterpret_cast<void *>(reinterpret_cast<char *>(alloc_result.packed_base) + layout.offsets[i]),
                    layout.buffer_sizes[i]
                );
                dst[i].owner_task_id = result.task_id();
                result.materialize_output(dst[i]);
            }
        }
        // A slot is a value, so this is one memcpy of scalar_count entries. The trailing
        // padding of this task's cache-line-aligned region keeps whatever it held --
        // nothing reads past the count.
        args.pack_scalars(scalar_data());

        // The task table's payload storage is raw shared memory that no constructor
        // runs over, so an unset predicate reads back as whatever the slot last held —
        // and compact_live_image translates predicate.addr as a graph-heap address
        // for every submitted slot. An ordinary task overwrites this right
        // after init(); alloc_tensors() initializes its hidden-alloc payload
        // directly without calling init().
        predicate = DispatchPredicate{};
        dump_metadata = {};
        dump_source_offset = 0;
#if SIMPLER_DFX
        dump_metadata.dump_arg_mask = args.dump_arg_mask();
        dump_metadata.dump_arg_flags = args.dump_arg_index_ambiguous_mask();
        memcpy(dump_metadata.scalar_dtypes, args.scalar_dtypes(), args.scalar_count() * sizeof(uint8_t));
#endif

        reset_execution_state();
    }

    // Only execution progress: argument regions, predicate and dump metadata survive replay.
    void reset_execution_state() {
        early_dispatch_state.store(EARLY_DISPATCH_NONE, std::memory_order_relaxed);
        for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++)
            staged_core_mask[w].store(0, std::memory_order_relaxed);
        published_block_count.store(0, std::memory_order_relaxed);
        early_dispatch_launch_state.store(EARLY_DISPATCH_LAUNCH_NONE, std::memory_order_relaxed);
        running_slot_count.store(0, std::memory_order_relaxed);
        early_sync_drain_state.store(EARLY_SYNC_DRAIN_NONE, std::memory_order_relaxed);
    }

    // This task's other two records, defined below once ChipTaskStorage is complete.
    TaskDescriptor &to_descriptor();
    const TaskDescriptor &to_descriptor() const;
    ChipTaskSlotState &to_slot();
    const ChipTaskSlotState &to_slot() const;
};

// TaskPayload layout verification (offsetof requires complete type). The counts
// and region deltas share the first cache line, the early-dispatch atomics own the
// second, and the AICPU-only predicate + dump metadata own the third.
static_assert(offsetof(TaskPayload, tensors) == 12, "region deltas must follow the three counts");
static_assert(
    offsetof(TaskPayload, dump_signature_offset) + sizeof(uint32_t) <= 64,
    "argument regions and bound entries must fit the first cache line"
);
static_assert(
    offsetof(TaskPayload, staged_core_mask) == 64,
    "the early-dispatch atomics own cache line 1: they are written during staging while "
    "line 0's counts and deltas are read at dispatch, so sharing a line would false-share"
);
static_assert(offsetof(TaskPayload, predicate) == 128, "dispatch predicate owns cache line 2");
static_assert(
    offsetof(TaskPayload, dump_metadata) + sizeof(ArgsDumpTaskMetadata) <= 192,
    "dump metadata must fit the predicate's cache line"
);
static_assert(sizeof(TaskPayload) == 192, "TaskPayload is three cache lines and independent of every argument cap");
// compact_live_image restacks the payload segment with one memcpy and the device
// copy moves the whole image, so the payload has to be a POD wire struct. Deleting
// SelfRelativePtr's copy operations does not cost it that — a deleted special member
// is trivial — but only an assertion keeps a future member from doing so silently.
static_assert(
    std::is_trivially_copyable_v<TaskPayload> && std::is_standard_layout_v<TaskPayload>,
    "TaskPayload crosses to the device by memcpy"
);
static_assert(sizeof(simpler::hbg::Tensor) == 128, "simpler::hbg::Tensor must be 2 cache lines");

/**
 * Per-task slot scheduling state. Only the scheduler mutates it, but it lives
 * wherever its ChipTaskStorage does: the SM image's storage segment for a
 * GLOBAL task, the GraphExecution image for a SUB_TASK one.
 *
 * 64 bytes = one cache line. Under the polling completion model a task's
 * readiness is derived from its producers' completion state; producer completion
 * is published by marking this task complete + draining its wake list. There is
 * no fanout adjacency, refcount, or per-task lock here.
 *
 * Completion state is not here. It lives in a byte-per-task array — the shared
 * memory task header's for a GLOBAL task, the GraphExecution's for a SUB_TASK
 * one — because a fanin scan reads many producers' states at once, which a
 * cache line of that array answers and would take one line per producer inside
 * this struct's stride.
 */
struct alignas(64) ChipTaskSlotState {
    // --- Wake list: last-fanin notification (intrusive, lock-free) ---
    // A pending consumer whose fanin scan finds an unmet producer registers on
    // that producer's wake list (CAS push through next_in_wake_list). On
    // completion the producer atomic-exchanges wake_list_head to
    // WAKE_LIST_SENTINEL and routes every waiter. Reset to nullptr at init.
    std::atomic<ChipTaskSlotState *> wake_list_head{nullptr};
    ChipTaskSlotState *next_in_wake_list{nullptr};

    // --- ED publish list: the early-dispatch dual of the wake list above ---
    // An ED candidate whose fanin scan finds an unpublished producer registers
    // on that producer's publish list (CAS push through
    // next_in_ed_publish_list). When the producer's last logical block is
    // published, the dispatch path exchanges ed_publish_list_head to
    // ED_PUBLISH_LIST_SENTINEL — sealing the list forever — and hands the
    // detached waiters to the pending-drain queue for an idle thread to
    // rescan. A registration CAS that meets the sentinel knows the producer is
    // published and advances its scan instead of hanging. Only candidates and
    // their producers ever touch these.
    std::atomic<ChipTaskSlotState *> ed_publish_list_head{nullptr};
    ChipTaskSlotState *next_in_ed_publish_list{nullptr};

    // Graph membership, and which of the two Graph structs this points at is
    // decided by task_kind rather than by anything stored here:
    //
    //   nullptr                        an ordinary task, in no Graph — and the
    //                                  outer Graph task too until shell initialization
    //                                  installs its execution, because the
    //                                  Graph itself is named by the
    //                                  descriptor's graph_image_offset
    //                                  rather than by any address
    //   != nullptr, task_kind == GRAPH the outer Graph task, pointing at its
    //                                  GraphExecution
    //   != nullptr, task_kind != GRAPH a sub-task, pointing at the
    //                                  GraphExecution it belongs to
    //
    // So every reader must test task_kind before casting, and complete_task
    // routes on exactly that pair: a null context or a GRAPH kind takes the
    // ordinary global fanout, anything else is counted against its Graph. A
    // shell initialization that fails leaves this nullptr, so the
    // outer task cannot be mistaken for a sub-task.
    // M publishes the shell while completion may already be releasing its fanin.
    std::atomic<void *> graph_context{nullptr};

    // Graph-only scheduling metadata, paired with graph_context above. Readiness
    // uses the shared intrusive wake-list fields; this local id identifies the task
    // in the saved fanin CSR, and is the same value TaskId::make_sub_task packs into
    // the low field. Ordinary tasks leave both Graph fields -1/null.
    int32_t sub_task_local_id{-1};

    std::atomic<int16_t> completed_subtasks{0};  // Each core completion increments by 1
    int16_t total_required_subtasks{0};          // = logical_block_num * popcount(active_mask)
    int16_t logical_block_num{1};                // Total logical blocks (set by orchestrator)
    // Next block to dispatch. Normal dispatch and late early-dispatch stagers
    // can run concurrently after a partial staged release. All paths claim
    // ranges through claim_block_range().
    std::atomic<int16_t> next_block_idx{0};

    // Completion-chain scan cursor: the fanin-row index this task last hung at
    // in the wake list. The state a producer publishes is monotone, so indices
    // above the cursor stay completed forever and every reclassification
    // resumes here instead of re-walking the row's completed tail. 0xFFFF =
    // never hung; the scan start folds it to the row's last index. The
    // classifier owning this task is its only writer, so a plain field
    // suffices.
    //
    // The row it indexes is the payload's inline fanin region for a GLOBAL task
    // and the Graph's fanin CSR row for a SUB_TASK one. The CSR row is
    // bounded by the sub-task cap rather than by CHIP_MAX_FANIN, which is
    // why neither cursor is a byte.
    uint16_t wake_scan_cursor{0xFFFF};

    // Publish-list scan cursor of an ED candidate: the fanin-row index this
    // task is hung on in the publish list. The row is sorted and the state byte
    // is monotone, so indices above the cursor are known-published forever
    // and every rescan resumes here — each row entry is loaded once per life.
    //
    // The row it indexes is the payload's inline fanin region for a GLOBAL task
    // and the Graph's fanin CSR row for a SUB_TASK one, so it is bounded
    // by the wider of the two: append_fanin_or_fail hard-caps an inline row at
    // CHIP_MAX_FANIN, while a sub-task's row has no cap of its own and is
    // bounded only by the body's task count. That is why this is not a byte —
    // a truncated cursor would report a row scanned that was not, and stage a
    // candidate whose producers have not all published.
    uint16_t ed_publish_scan_cursor{0};

    // --- Set per-submit (depend on task inputs) ---
    LaneMask active_mask;  // Bitmask of active subtask slots (set once)
    // Single per-task attributes byte (early-dispatch hint, sync_start,
    // has_predicate, selective timing tag). Lives on slot_state (not payload) so
    // fanin walks and the completion path read them off the already-hot producer
    // slot_state cache line. Plain-write (set once at submit, before the slot is
    // scheduler-visible).
    TaskAttrs task_attrs{};
    // Set by any subtask FIN that pushed a deferred-completion CONDITION to the
    // runtime mailbox; read by the last subtask FIN to decide inline vs
    // MPSC-deferred completion. The release write is sequenced before
    // on_subtask_complete's acq_rel fetch_add and the acquire read after.
    std::atomic<bool> any_subtask_deferred{false};
    TaskKind task_kind{TaskKind::KERNEL};

    // Early-dispatch verdicts. A GLOBAL task's are decided by the host
    // orchestrator once its fanin region is final, and a sub-task's are
    // replayed from its Graph at materialization, which also applies
    // per-invocation root eligibility and placement tracking. The host or M
    // owns these writes until the slot becomes schedulable.
    //   ED_FLAG_CANDIDATE  every producer carries allow_early_resolve, no
    //                      dispatch predicate, dispatchable shape, fanin >= 1
    //   ED_FLAG_TRACKED    a consumer needs this task's placement state, either
    //                      as a direct input or as part of its predecessor Graph
    uint8_t ed_flags{0};

    ChipTaskState initial_task_state{CHIP_TASK_PENDING};  // Host-established state, immutable during execution
    // Preserves external readiness until M publishes the shell. The two RMWs
    // hand off through this latch so either P sees the shell or M sees readiness.
    std::atomic<bool> graph_ready_latch{false};
    bool may_defer{false};  // LaunchSpec allows deferred completion on at least one role.

    int32_t claim_block_range(int32_t block_limit, int32_t max_count, int32_t &start) {
        int16_t current = next_block_idx.load(std::memory_order_relaxed);
        while (current < block_limit && max_count > 0) {
            int32_t count = block_limit - current;
            if (count > max_count) count = max_count;
            int16_t desired = static_cast<int16_t>(current + count);
            if (next_block_idx.compare_exchange_weak(
                    current, desired, std::memory_order_seq_cst, std::memory_order_relaxed
                )) {
                start = current;
                return count;
            }
        }
        start = current;
        return 0;
    }

    void mark_any_subtask_deferred() { any_subtask_deferred.store(true, std::memory_order_release); }

    bool has_any_subtask_deferred() const { return any_subtask_deferred.load(std::memory_order_acquire); }

    // The task table owns logical completion; this is the all-FIN deferred phase.
    bool has_finished_deferred_subtasks() const {
        return total_required_subtasks > 0 &&
               completed_subtasks.load(std::memory_order_acquire) == total_required_subtasks &&
               has_any_subtask_deferred();
    }

    // Restore progress before any reader of this invocation, after prior device users have retired.
    // Prepared task kind, ED qualification, shape and attributes remain unchanged.
    // The owning table restores the separate completion byte; an open wake list starts null.
    void reset_execution_state() {
        wake_list_head.store(nullptr, std::memory_order_relaxed);
        next_in_wake_list = nullptr;
        any_subtask_deferred.store(false, std::memory_order_relaxed);
        completed_subtasks.store(0, std::memory_order_relaxed);
        next_block_idx.store(0, std::memory_order_relaxed);
        sub_task_local_id = -1;
        graph_context.store(nullptr, std::memory_order_relaxed);
        graph_ready_latch.store(false, std::memory_order_relaxed);
        ed_publish_scan_cursor = 0;
        wake_scan_cursor = 0xFFFF;
        ed_publish_list_head.store(nullptr, std::memory_order_relaxed);
        next_in_ed_publish_list = nullptr;
    }

    void reset_for_reuse() {
        reset_execution_state();
        task_kind = TaskKind::KERNEL;
        ed_flags = 0;
        may_defer = false;
        initial_task_state = CHIP_TASK_PENDING;
        // Shape and attributes are assigned by the submitter; payload has its own initializer.
    }

    // This task's other two records, defined below once ChipTaskStorage is complete.
    // They are that type's layout rather than stored state: a record is always a
    // member of one, so the distances are fixed and no delta is kept here.
    TaskPayload &to_payload();
    const TaskPayload &to_payload() const;
    TaskDescriptor &to_descriptor();
    const TaskDescriptor &to_descriptor() const;
};

static_assert(sizeof(ChipTaskSlotState) == 64);
static_assert(offsetof(ChipTaskSlotState, active_mask) == 56);
// Pins the widest-first order that leaves the record padding-free: every member
// before `reserved` is naturally aligned where the one before it ends.
static_assert(
    offsetof(ChipTaskSlotState, ed_publish_list_head) == 16, "the ED publish pair sits right after its wake-list twin"
);
static_assert(offsetof(ChipTaskSlotState, initial_task_state) == 61, "ChipTaskSlotState grew interior padding");

// =============================================================================
// Per-Task Storage
// =============================================================================

/**
 * One task's three shared-memory records, held together so their relative
 * positions are a property of this type rather than data any of them stores.
 *
 * Every hbg task's records live in one of these — that is the invariant the
 * accessors below rest on, and none of the three types may be instantiated on its
 * own. A GLOBAL task's storage sits in the shared-memory storage segment, indexed by
 * its local task id (SharedMemoryTaskHeader::storage_at); a sub-task's sits in
 * its Graph's execution storage, indexed by its position in the body
 * (GraphExecution::task_at). The two therefore share one addressing rule, which is
 * what lets the scheduler reach a task's descriptor and payload from its slot state
 * with neither record naming the other.
 *
 * Field order is part of the layout AICore reads: it resolves a descriptor and a
 * payload from this type's base by the byte offsets in scheduler_graph.h. That
 * header is A5-only and cannot be reached from here, so the reverse lookup lives
 * on the A5 side, in scheduler.h — the asserts below only pin this type's own
 * shape.
 */
struct alignas(64) ChipTaskStorage {
    TaskDescriptor task;
    ChipTaskSlotState slot;
    // The payload carries its argument regions as deltas into pools past the task
    // array, so its size is the same for every task and the storage array strides by
    // this type.
    TaskPayload payload;
    // Restore the submission fields needed by a writable scheduler slot.
    // The argument pools and the deltas naming them stay together in RTS storage.
    void bind_initial_task(const ChipTaskStorage &initial) {
        task = initial.task;
        slot.total_required_subtasks = initial.slot.total_required_subtasks;
        slot.logical_block_num = initial.slot.logical_block_num;
        slot.active_mask = initial.slot.active_mask;
        slot.task_attrs = initial.slot.task_attrs;
        slot.may_defer = initial.slot.may_defer;
        slot.task_kind = initial.slot.task_kind;
        slot.ed_flags = initial.slot.ed_flags;
        slot.initial_task_state = initial.slot.initial_task_state;
        payload.image_arguments = &initial.payload;
        payload.tensor_count = initial.payload.tensor_count;
        payload.scalar_count = initial.payload.scalar_count;
        payload.fanin_count = initial.payload.fanin_count;
        payload.predicate = initial.payload.predicate;
        payload.dump_metadata = initial.payload.dump_metadata;
    }
};

// offsetof is defined for a standard-layout type, which is what the accessors need.
static_assert(std::is_standard_layout_v<ChipTaskStorage>);
static_assert(std::is_trivially_destructible_v<ChipTaskStorage>);
static_assert(sizeof(ChipTaskStorage) == 320);
static_assert(offsetof(ChipTaskStorage, slot) == sizeof(TaskDescriptor));
static_assert(offsetof(ChipTaskStorage, payload) == offsetof(ChipTaskStorage, slot) + sizeof(ChipTaskSlotState));

// A record's siblings, reached by ChipTaskStorage's own layout. Valid because none of
// the three types is ever instantiated outside one — that is the invariant the whole
// set rests on, and the only thing a caller has to keep true.
//
// Each distance is a function-local compile-time constant, so an accessor is one
// constant displacement and nothing about the layout leaks into a namespace. They are
// ptrdiff_t because half of them are negative.
#define CHIP_TASK_STORAGE_DELTA(from, to) \
    (static_cast<ptrdiff_t>(offsetof(ChipTaskStorage, to)) - static_cast<ptrdiff_t>(offsetof(ChipTaskStorage, from)))

inline ChipTaskSlotState &TaskDescriptor::to_slot() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(task, slot);
    return *reinterpret_cast<ChipTaskSlotState *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const ChipTaskSlotState &TaskDescriptor::to_slot() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(task, slot);
    return *reinterpret_cast<const ChipTaskSlotState *>(reinterpret_cast<const char *>(this) + kDelta);
}
inline TaskPayload &TaskDescriptor::to_payload() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(task, payload);
    return *reinterpret_cast<TaskPayload *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const TaskPayload &TaskDescriptor::to_payload() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(task, payload);
    return *reinterpret_cast<const TaskPayload *>(reinterpret_cast<const char *>(this) + kDelta);
}

inline TaskDescriptor &ChipTaskSlotState::to_descriptor() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(slot, task);
    return *reinterpret_cast<TaskDescriptor *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const TaskDescriptor &ChipTaskSlotState::to_descriptor() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(slot, task);
    return *reinterpret_cast<const TaskDescriptor *>(reinterpret_cast<const char *>(this) + kDelta);
}
inline TaskPayload &ChipTaskSlotState::to_payload() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(slot, payload);
    return *reinterpret_cast<TaskPayload *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const TaskPayload &ChipTaskSlotState::to_payload() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(slot, payload);
    return *reinterpret_cast<const TaskPayload *>(reinterpret_cast<const char *>(this) + kDelta);
}

inline TaskDescriptor &TaskPayload::to_descriptor() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(payload, task);
    return *reinterpret_cast<TaskDescriptor *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const TaskDescriptor &TaskPayload::to_descriptor() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(payload, task);
    return *reinterpret_cast<const TaskDescriptor *>(reinterpret_cast<const char *>(this) + kDelta);
}
inline ChipTaskSlotState &TaskPayload::to_slot() {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(payload, slot);
    return *reinterpret_cast<ChipTaskSlotState *>(reinterpret_cast<char *>(this) + kDelta);
}
inline const ChipTaskSlotState &TaskPayload::to_slot() const {
    constexpr ptrdiff_t kDelta = CHIP_TASK_STORAGE_DELTA(payload, slot);
    return *reinterpret_cast<const ChipTaskSlotState *>(reinterpret_cast<const char *>(this) + kDelta);
}

#undef CHIP_TASK_STORAGE_DELTA

// Sentinel marking a wake list as "owner already completed; no more
// registrations accepted". Distinct from any real slot_state pointer.
inline ChipTaskSlotState *const WAKE_LIST_SENTINEL = reinterpret_cast<ChipTaskSlotState *>(static_cast<uintptr_t>(0x1));

// Publish-list analog: "owner already published; no more registrations". Set
// once by the owner's publish event, never cleared within a run.
inline ChipTaskSlotState *const ED_PUBLISH_LIST_SENTINEL =
    reinterpret_cast<ChipTaskSlotState *>(static_cast<uintptr_t>(0x1));
