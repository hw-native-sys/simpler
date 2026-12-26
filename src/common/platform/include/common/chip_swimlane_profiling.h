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
 * @file chip_swimlane_profiling.h
 * @brief Performance profiling data structures
 *
 * Architecture: Fixed header + per-core/thread buffer states + optional phase profiling region
 *
 * Memory layout (shared memory between Host and Device):
 * ┌─────────────────────────────────────────────────────────────┐
 * │ ChipSwimlaneDataHeader (fixed header)                         │
 * │  - ReadyQueue (FIFO, capacity=PLATFORM_PROF_READYQUEUE_SIZE)│
 * │  - num_cores, chip_swimlane_level                             │
 * │  - num_sched_phase_threads, num_orch_phase_threads,         │
 * │    num_phase_cores, core_to_thread[]                        │
 * ├─────────────────────────────────────────────────────────────┤
 * │ ChipSwimlaneAicpuTaskPool[0..num_cores-1]                     │
 * │  - head:       active ChipSwimlaneAicpuTaskBuffer + counters  │
 * │  - free_queue: SPSC ring of recycled buffers                │
 * ├─────────────────────────────────────────────────────────────┤
 * │ ChipSwimlaneAicoreTaskPool[0..num_cores-1]                    │
 * │  - head:       active ChipSwimlaneAicoreTaskBuffer (AICore    │
 * │                dcci-polls; AICPU rotates at dispatch        │
 * │                boundaries by counting per-core dispatches   │
 * │                and bumping current_buf_seq when the count   │
 * │                crosses PLATFORM_AICORE_BUFFER_SIZE)         │
 * │  - free_queue: SPSC ring of recycled AICore buffers         │
 * ├─────────────────────────────────────────────────────────────┤
 * │ ChipSwimlaneAicpuSchedPhasePool[0..MAX_AICPU_THREADS-1]       │
 * │  - head, free_queue; header records the active thread count │
 * ├─────────────────────────────────────────────────────────────┤
 * │ ChipSwimlaneAicpuOrchPhasePool[0..num_orch_phase_threads-1]   │
 * │  - head, free_queue                                         │
 * └─────────────────────────────────────────────────────────────┘
 *
 * Actual ChipSwimlaneAicpuTaskBuffer / ChipSwimlaneAicpuSchedPhaseBuffer /
 * ChipSwimlaneAicpuOrchPhaseBuffer / ChipSwimlaneAicoreTaskBuffer are allocated
 * dynamically by Host and pushed into the per-core/thread free_queue.
 *
 * Base size = sizeof(ChipSwimlaneDataHeader) + num_cores * sizeof(ChipSwimlaneAicpuTaskPool)
 * With phases = Base + num_cores * sizeof(ChipSwimlaneAicoreTaskPool)
 *                    + PLATFORM_MAX_AICPU_THREADS * sizeof(ChipSwimlaneAicpuSchedPhasePool)
 *                    + num_orch_phase_threads  * sizeof(ChipSwimlaneAicpuOrchPhasePool)
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/core_type.h"
#include "common/dfx_execution.h"
#include "common/host_phase_kind.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/scheduler_profiling.h"
// The owning runtime's task handle. Each runtime has its own TaskId in its own
// namespace, and the include path resolves this bare name to whichever runtime is
// being built: src/common/<runtime> is on that build's include path, and reaching
// both headers from one scope is a compile error rather than a silent pick.
#include "task_id.h"

// Launch metadata for a caller-owned replay window, independent of terminal-bank availability.
inline constexpr uint32_t SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW = 1u << 5;

// =============================================================================
// chip swimlane_level — granularity ladder for the chip swimlane profiler.
//
// Each level is a strict superset of the previous: higher levels add the data
// described by their name on top of all lower-level data. Naming describes
// what is NEWLY captured at that level (incremental view), so gate sites read
// naturally — e.g. `if (level >= SCHED_PHASES)` means "this section runs when
// scheduler phase records are being collected (or any higher tier)".
//
// Transported via the per-invocation Runtime descriptor (host → AICPU)
// and `CallConfig::enable_chip_swimlane` (Python → C). The wire
// representation stays integer (uint32_t / int32_t) for ABI stability; this
// enum is the canonical in-code type used for comparisons.
// =============================================================================
enum class ChipSwimlaneLevel : uint32_t {
    DISABLED = 0,         // No collection at all
    TASK_TIMING = 1,      // AICore per-task start/end timestamps + task record buffer
    SCHEDULE_TIMING = 2,  // + Scheduler per-task dispatch/finish timestamps
    SCHED_PHASES = 3,     // + scheduler main-loop phase records (SCHED_COMPLETE/DISPATCH/IDLE_WAIT)
    ORCH_PHASES = 4,      // + orchestrator phase records
};

// =============================================================================
// ChipSwimlaneAicpuTaskRecord - AICPU-side timing record
// =============================================================================

/**
 * AICPU Scheduler timing record. The minimal AICPU-only payload after the
 * AICore-as-producer split: identity (task_token, core_type) and
 * AICore-side timing (start/end) all live in ChipSwimlaneAicoreTaskRecord; the
 * AICPU record carries only the two timestamps the AICore side cannot produce
 * (the scheduler's dispatch/finish), plus the host-side join key against the
 * AICore stream.
 *
 *   - dispatch_time : AICPU timestamp when DATA_MAIN_BASE was written.
 *   - finish_time   : AICPU timestamp when AICPU observed FIN.
 *   - reg_task_id   : per-core monotonic dispatch token; join key against
 *                     ChipSwimlaneAicoreTaskRecord.reg_task_id.
 *
 * Host post-processing pulls task_token + start_time + end_time from
 * the matched AICore record, derives core_type from the per-core static
 * table published via ChipSwimlaneCollector::set_core_types, and emits
 * func_id = -1 (resolved post-process by `swimlane_converter.py` from
 * deps.json's `kernel_ids[]`). Same path TASK_TIMING (level=1) uses.
 *
 * Fanout edges live in the static DAG (deps.json from dep_gen) — not in
 * this record. Keeping fanout out of the hot AICPU commit path avoids a
 * per-task ~1 KB GM store + a linked-list walk on the scheduler's
 * critical fanin tail. `swimlane_converter.py` joins deps.json at
 * post-process time.
 *
 * Layout: 16B timing + 4B reg_task_id → 20B logical; `aligned(32)` rounds
 * the struct size up to 32B (compiler-inserted trailing pad) and forces
 * 32B placement alignment so each record sits in one half of a 64B cache
 * line. Two records per cache line.
 */
struct ChipSwimlaneAicpuTaskRecord {
    uint64_t dispatch_time;  // AICPU timestamp: when task was dispatched to AICore
    uint64_t finish_time;    // AICPU timestamp: when AICPU observed task completion
    uint32_t reg_task_id;    // Per-core dispatch token; host join key vs AICore record
} __attribute__((aligned(32)));

static_assert(sizeof(ChipSwimlaneAicpuTaskRecord) == 32, "ChipSwimlaneAicpuTaskRecord must be 32B");

// =============================================================================
// ChipSwimlaneAicoreTaskRecord - Slim AICore-Only Record (written by AICore, read by Host)
// =============================================================================

/**
 * Slim per-task record written by AICore directly into its own per-core
 * output buffer (no staging slot, no AICPU read). AICPU never touches this
 * record at TASK_TIMING (level=1); at SCHEDULE_TIMING+ the host joins it
 * against the active Scheduler producer's record stream on `reg_task_id`
 * (NOT `task_token`).
 *
 * Two identity fields with different roles:
 *
 * - `task_token` — the task identity, in whatever layout the minting runtime
 *   uses. Per-task unique. AICore reads it from
 *   `LocalContext.async_ctx.task_token` (already in the dispatch
 *   payload's cache line). The host pulls it from here as the canonical
 *   task id at ALL levels — the AICPU record carries no
 *   identity after the slim-down (only dispatch/finish timestamps and the
 *   reg_task_id join key), so AICore is the single source of truth for
 *   task identity. NOT a join key on its own: SPMD `block_num > num_cores`,
 *   MIX cluster spread, and pipeline dual-issue all dispatch the same
 *   `task_token` multiple times to the same core, each producing one
 *   AICore execution record sharing the same token. The host disambiguates
 *   by `reg_task_id` below.
 *
 * - `reg_task_id` — the per-core dispatch token (low 32 bits of the
 *   per-core monotonic `dispatch_seq`). Per-dispatch unique within a core.
 *   At level≥2 the host uses this as the join key against the AICPU
 *   record stream's `ChipSwimlaneAicpuTaskRecord.reg_task_id`. Each dispatch
 *   produces one AICore record + one AICPU record sharing the same
 *   reg_task_id, giving a clean 1:1 join even when multiple dispatches
 *   of the same task land on the same core.
 *
 * Layout: 24B identity/timing + 4B reg_task_id + 4B receive_to_start delta →
 * 32B (half a cache line). Two records pack into one cache line so AICore's
 * per-task store is at most a single line commit + dcci.
 *
 * receive_to_start_cycles measures local execution setup. Dispatch-driven
 * cores capture receive_time after reading the task register; self-scheduling
 * cores capture it on entry to prepared-payload execution. The interval can
 * include cache acquisition, acknowledgment and profiling-buffer waits.
 * Host derives:
 *   - receive_time  = start_time - receive_to_start_cycles
 *   - propagation   = receive_time - dispatch_ts (AICPU view)
 *   - local_setup   = receive_to_start_cycles
 * The 32-bit delta represents intervals below 2^32 ticks (about 4.3 s at 1 GHz).
 */
struct ChipSwimlaneAicoreTaskRecord {
    uint64_t start_time;   // Post-dcci+ack timestamp (kernel begins next)
    uint64_t end_time;     // Post-kernel timestamp
    TaskId task_token;     // identity, in the minting runtime's layout (NOT join key)
    uint32_t reg_task_id;  // Per-core dispatch token — host join key vs AICPU stream
    union {
        uint32_t receive_to_start_cycles;  // Local setup interval: start_time - receive_time
        uint32_t percounter_block_shape;   // [block count:16, block index:16] for calendar task records
    };
} __attribute__((aligned(32)));

static_assert(sizeof(ChipSwimlaneAicoreTaskRecord) == 32, "ChipSwimlaneAicoreTaskRecord must be 32B");

// =============================================================================
// TypedBuffer<Record, N> - Templated Fixed-Size Profiling Buffer
// =============================================================================

/**
 * Generic fixed-capacity profiling buffer: contiguous record array followed
 * by a producer-written count. Layout matches the legacy ChipSwimlaneAicpuTaskBuffer so the
 * host allocator and the AICPU consumer can treat all concrete instances
 * uniformly.
 *
 * Concrete instantiations live below as `using` aliases.
 *   - ChipSwimlaneAicpuTaskBuffer        — AICPU-written, rotated, ready-queue tagged kind=AicpuTask
 *   - ChipSwimlaneAicoreTaskBuffer — AICore-written, rotated by AICPU and
 *                           handed to the Host through the shared ready queue
 */
template <typename Record, size_t N>
struct TypedBuffer {
    Record records[N];
    volatile uint32_t count;
    // Stamped once at acquisition. A replay shares the recording key but
    // uses its own execution sequence. The pair selects the host destination.
    uint64_t recording_key;
    // Buffer rotation within one execution and producer stream.
    uint32_t local_seq;
    uint64_t execution_sequence;  // Device execution boundary, or zero for run-scoped collection.
} __attribute__((aligned(64)));

using ChipSwimlaneAicpuTaskBuffer = TypedBuffer<ChipSwimlaneAicpuTaskRecord, PLATFORM_PROF_BUFFER_SIZE>;

// AICore buffer is rotated like ChipSwimlaneAicpuTaskBuffer: a small fixed capacity per
// buffer plus a per-core pool, so an arbitrarily long run never wraps.
// Per-buffer capacity is a power of two so the AICore-local
// `slot_within_buf` increment lowers to a bitwise AND for boundary checks.
constexpr int PLATFORM_AICORE_BUFFER_SIZE = 1024;
static_assert(
    (PLATFORM_AICORE_BUFFER_SIZE & (PLATFORM_AICORE_BUFFER_SIZE - 1)) == 0,
    "PLATFORM_AICORE_BUFFER_SIZE must be a power of two"
);

// PLATFORM_AICORE_BUFFERS_PER_CORE is declared in platform_config.h so the
// ready-queue capacity formula there can include the AICore pool's worst-case
// burst depth alongside the AICPU and Phase pools.

using ChipSwimlaneAicoreTaskBuffer = TypedBuffer<ChipSwimlaneAicoreTaskRecord, PLATFORM_AICORE_BUFFER_SIZE>;

// The run identity in TypedBuffer costs no device memory: it occupies the
// alignment tail `records[] + count` already had. These pin that — a record
// size or capacity change that makes identity grow the buffer has to be a
// deliberate decision, not a silent allocation increase on every core's pool.
static_assert(
    sizeof(ChipSwimlaneAicpuTaskBuffer) ==
        ((sizeof(ChipSwimlaneAicpuTaskRecord) * PLATFORM_PROF_BUFFER_SIZE + 4 + 63) / 64) * 64,
    "run identity grew ChipSwimlaneAicpuTaskBuffer past its former alignment tail"
);
static_assert(
    sizeof(ChipSwimlaneAicoreTaskBuffer) ==
        ((sizeof(ChipSwimlaneAicoreTaskRecord) * PLATFORM_AICORE_BUFFER_SIZE + 4 + 63) / 64) * 64,
    "run identity grew ChipSwimlaneAicoreTaskBuffer past its former alignment tail"
);

// =============================================================================
// ChipSwimlaneFreeQueue - SPSC Lock-Free Queue for Free Buffers
// =============================================================================

/**
 * Single Producer Single Consumer (SPSC) lock-free queue for free buffer management
 *
 * Producer: Host (ProfMemoryManager thread) pushes newly allocated buffers
 * Consumer: Device (AICPU thread) pops buffers when switching
 *
 * Queue semantics:
 * - Empty: head == tail
 * - Full: (tail - head) >= PLATFORM_PROF_SLOT_COUNT
 * - Capacity: PLATFORM_PROF_SLOT_COUNT buffers
 *
 * Memory ordering:
 * - Device pop: rmb() → read tail → read buffer_ptrs[head % COUNT] → rmb() → write head → wmb()
 * - Host push: write buffer_ptrs[tail % COUNT] → wmb() → write tail → wmb()
 */
struct ChipSwimlaneFreeQueue {
    volatile uint64_t buffer_ptrs[PLATFORM_PROF_SLOT_COUNT];  // Free buffer addresses
    volatile uint32_t head;                                   // Consumer read position (Device increments)
    volatile uint32_t tail;                                   // Producer write position (Host increments)
    uint32_t pad[13];                                         // Pad to 128 bytes (aligned to cache line)
} __attribute__((aligned(64)));

static_assert(sizeof(ChipSwimlaneFreeQueue) == 128, "ChipSwimlaneFreeQueue must be 128 bytes for cache alignment");

// =============================================================================
// ChipSwimlaneActiveHead - Shared "Active Buffer" Cache Line
// =============================================================================

/**
 * Single cache-line head describing the per-pool active buffer.
 *
 * Shared by all four pool kinds (AicpuTask / AicpuSchedPhase / AicpuOrchPhase / AicoreTask). The
 * field set is intentionally uniform — every pool needs:
 *   - current_buf_ptr      : device address of the buffer the producer is
 *                            currently writing into (0 = no active buffer)
 *   - current_buf_seq      : monotonic sequence number; bumped on every
 *                            rotation. For AICore this doubles as the
 *                            "generation" the per-core local state compares
 *                            against to detect a rotation.
 *   - total_record_count   : producer-maintained tally; host cross-checks at
 *                            end-of-run that `collected + dropped == total`.
 *   - dropped_record_count : producer-maintained tally; counts records lost
 *                            (free_queue empty / overwrite / no buffer).
 *
 * AICPU is the only writer of every head. Self-scheduling cores publish the
 * active buffer's committed count, which the AICPU collector observes before
 * updating this head and rotating through the same queues. AICore only reads
 * current_buf_ptr/current_buf_seq; the Host reads settled counts at drain time.
 *
 * Race avoidance for AicoreTask pools: AICPU rotates strictly before
 * `write_reg(DATA_MAIN_BASE)` for the first task of a new BUFFER_SIZE batch.
 * The runtime's completion-before-dispatch invariant (AICore is single-
 * threaded per core and AICPU does not dispatch task K+1 until K FIN'd)
 * guarantees all prior tasks have FIN'd at rotation time, so AICore has
 * already finished writing their records (and dcci'd them out) into the
 * old buffer before AICPU enqueues it to ready_queue.
 */
struct ChipSwimlaneActiveHead {
    volatile uint64_t current_buf_ptr;         // 8 — active buffer device address (0 = none)
    volatile uint32_t current_buf_seq;         // 4 — monotonic seq / AICore rotation generation
    volatile uint32_t total_record_count;      // 4 — producer-attempted writes
    volatile uint32_t dropped_record_count;    // 4 — producer-dropped writes
    volatile uint32_t live_record_count;       // 4 — writes into the buffer currently active
    volatile uint32_t published_record_count;  // 4 — writes in buffers handed to the host
    volatile uint32_t published_buffer_count;  // 4 — buffers handed to the host, zero-record ones included
    uint32_t pad[8];                           // 32 → 64B
} __attribute__((aligned(64)));

static_assert(sizeof(ChipSwimlaneActiveHead) == 64, "ChipSwimlaneActiveHead must be one cache line");
// Cumulative record accounting occupies bytes [12, 32) of the producer head.
static_assert(offsetof(ChipSwimlaneActiveHead, total_record_count) == 12, "cumulative counter span drift");
static_assert(offsetof(ChipSwimlaneActiveHead, published_buffer_count) == 28, "cumulative counter span drift");

/**
 * Add `n` to a cumulative producer counter without wrapping.
 *
 * A wrapped counter is indistinguishable from a small one, and two counters
 * wrapping together can make a producer that lost 2^32 records read as one
 * that produced nothing. Saturating instead makes UINT32_MAX a reliable
 * "this count is no longer exact" sentinel that every reader can test.
 *
 * Single-writer: the owning AICPU thread is the only mutator of a given head.
 */
inline void chip_swimlane_add_saturating(volatile uint32_t &counter, uint32_t n) {
    const uint32_t current = counter;
    counter = (n > UINT32_MAX - current) ? UINT32_MAX : current + n;
}

// =============================================================================
// ChipSwimlaneRunTerminal - per-run terminal accounting snapshot
// =============================================================================

/**
 * One producer's final record accounting for one run, retained past that run.
 *
 * `chip_swimlane_aicpu_init` zeroes pool-head counters before producers start
 * each invocation. A producer copies its settled counters here at its last
 * flush; the entry stays readable until its bank is reused.
 *
 * A matching non-zero recording key identifies the one-shot producer's
 * snapshot. The host reads it only after device completion. Replay uses
 * execution END receipts for per-execution accounting.
 *
 * `total` and `dropped` are the two counters every pool class maintains.
 * `published_records` / `published_buffers` are what the producer actually
 * handed to the host, which no other field states: `total - dropped` counts
 * what the producer *meant* to deliver, and a handoff can still be lost
 * afterwards without either moving. `live_at_close` records whatever was still
 * in the active buffer when the producer closed; a non-zero value means the
 * settlement step did not run, so the other figures are not a closed set.
 * Retaining `live_at_close` is also what keeps a reader from having to inspect
 * the live head after the fence — a head a later run may already have reused.
 *
 * One entry per cache line, and the array start is line-aligned. The producer
 * publishes with `cache_flush_range`, which rounds to whole 64-byte lines, so
 * two entries sharing a line would let one producer's flush write back a stale
 * copy of the other's.
 */
struct ChipSwimlaneRunTerminal {
    volatile uint64_t recording_key;      // 8 — 0 = no snapshot in this entry
    volatile uint32_t total;              // 4 — total_record_count when the producer closed
    volatile uint32_t dropped;            // 4 — dropped_record_count when the producer closed
    volatile uint32_t published_records;  // 4 — records in buffers committed to the ready queue
    volatile uint32_t published_buffers;  // 4 — successful ready-queue commits
    volatile uint32_t live_at_close;      // 4 — records still unsettled in the active buffer
    uint32_t pad[9];                      // 36 → 64B
} __attribute__((aligned(64)));

static_assert(sizeof(ChipSwimlaneRunTerminal) == 64, "ChipSwimlaneRunTerminal must be one cache line");
static_assert(alignof(ChipSwimlaneRunTerminal) == 64, "ChipSwimlaneRunTerminal must be cache-line aligned");
static_assert(offsetof(ChipSwimlaneRunTerminal, total) == 8, "ChipSwimlaneRunTerminal::total offset drift");
static_assert(offsetof(ChipSwimlaneRunTerminal, dropped) == 12, "ChipSwimlaneRunTerminal::dropped offset drift");
static_assert(
    offsetof(ChipSwimlaneRunTerminal, published_records) == 16,
    "ChipSwimlaneRunTerminal::published_records offset drift"
);
static_assert(
    offsetof(ChipSwimlaneRunTerminal, published_buffers) == 20,
    "ChipSwimlaneRunTerminal::published_buffers offset drift"
);
static_assert(
    offsetof(ChipSwimlaneRunTerminal, live_at_close) == 24, "ChipSwimlaneRunTerminal::live_at_close offset drift"
);
// The device writes this entry and the host reads it back with a raw byte copy,
// so it is a wire struct. The compiler builtins are used rather than the
// `<type_traits>` spellings because this header is also compiled by ccec, which
// the standard library headers are not available to.
static_assert(__is_trivially_copyable(ChipSwimlaneRunTerminal), "ChipSwimlaneRunTerminal must be memcpy-able");
static_assert(__is_standard_layout(ChipSwimlaneRunTerminal), "ChipSwimlaneRunTerminal must be standard-layout");

/**
 * Producers that own a terminal entry, in bank order.
 *
 * The grid is dimensioned by platform maxima for the same reason the pool
 * arrays are: host and device must address it from a basis they cannot
 * disagree about.
 */
constexpr int PLATFORM_RUN_TERMINAL_AICPU_TASK_BASE = 0;
constexpr int PLATFORM_RUN_TERMINAL_AICORE_TASK_BASE = PLATFORM_MAX_CORES;
constexpr int PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE = 2 * PLATFORM_MAX_CORES;
constexpr int PLATFORM_RUN_TERMINAL_ORCH_PHASE_BASE = 2 * PLATFORM_MAX_CORES + PLATFORM_MAX_AICPU_THREADS;
constexpr int PLATFORM_RUN_TERMINAL_PRODUCERS = 2 * PLATFORM_MAX_CORES + 2 * PLATFORM_MAX_AICPU_THREADS;

// How many runs may hold a terminal snapshot at once. A bank is held by the
// recording that acquired it and comes back when that run's snapshot is reported,
// so this bounds concurrent *diagnostics*, not concurrent runs: a run that
// finds no free bank keeps its diagnostic and is ordered behind the ones ahead
// of it for that round. Device-side storage compiled by ccec for AICore, which
// must not pull in the host worker API, so the count lives here and the host
// collector maps recordings onto it.
constexpr int PLATFORM_RUN_TERMINAL_BANKS = 3;

inline size_t calc_run_terminal_bank_size() {
    return static_cast<size_t>(PLATFORM_RUN_TERMINAL_PRODUCERS) * sizeof(ChipSwimlaneRunTerminal);
}

// A whole number of cache lines, so aligning the array start aligns every entry
// in every bank rather than only the first bank's.
static_assert(
    (PLATFORM_RUN_TERMINAL_PRODUCERS * sizeof(ChipSwimlaneRunTerminal)) % 64 == 0,
    "a terminal bank must be a whole number of cache lines"
);

// The AICore pool's four counters split every dispatch into exactly one bucket:
// `live` while its buffer is still the active one, `published` once that buffer
// has been handed to the host, `dropped` when the dispatch had nowhere to land.
//
// `published + live + dropped == total` is a **checkpoint** identity, not a
// running invariant. A rotated-out buffer's count leaves `live` when the rotation
// stashes it and joins `published` only when the ACK gate releases it, so between
// those two points it is in neither — it is held in the AICPU-private
// pending-enqueue slot. The identity therefore holds after a flush whose publishes
// all succeeded, which is where the host reads these; it does not hold mid-run,
// and a check that assumes otherwise reports a loss that is really a hand-off in
// progress.
static_assert(
    offsetof(ChipSwimlaneActiveHead, dropped_record_count) ==
            offsetof(ChipSwimlaneActiveHead, total_record_count) + sizeof(uint32_t) &&
        offsetof(ChipSwimlaneActiveHead, live_record_count) ==
            offsetof(ChipSwimlaneActiveHead, dropped_record_count) + sizeof(uint32_t) &&
        offsetof(ChipSwimlaneActiveHead, published_record_count) ==
            offsetof(ChipSwimlaneActiveHead, live_record_count) + sizeof(uint32_t),
    "the four record counters must stay contiguous: the host clears them in one narrow write-back"
);

// =============================================================================
// Pool layouts: every pool = ActiveHead (64B) + ChipSwimlaneFreeQueue (128B) = 192B
// =============================================================================

/**
 * Per-core or per-thread AICPU-written pool (task profiling, sched-phase
 * profiling, or orch-phase profiling — all three share the same head +
 * free_queue plumbing; only the buffer payload type differs).
 *
 *   head:       cache line AICPU writes when rotating buffers
 *   free_queue: SPSC ring; host pushes recycled buffers, AICPU pops
 *
 * Buffer-type aliases (see further below) attach the payload type:
 *   - ChipSwimlaneAicpuTaskPool      → ChipSwimlaneAicpuTaskBuffer       (kind = AicpuTask)
 *   - ChipSwimlaneAicpuSchedPhasePool → ChipSwimlaneAicpuSchedPhaseBuffer (kind = AicpuSchedPhase)
 *   - ChipSwimlaneAicpuOrchPhasePool  → ChipSwimlaneAicpuOrchPhaseBuffer  (kind = AicpuOrchPhase)
 */
struct ChipSwimlaneAicpuTaskPool {
    ChipSwimlaneActiveHead head;       // 64B
    ChipSwimlaneFreeQueue free_queue;  // 128B
} __attribute__((aligned(64)));

static_assert(sizeof(ChipSwimlaneAicpuTaskPool) == 192, "ChipSwimlaneAicpuTaskPool must be 192 bytes");
// Lock the head@0 / free_queue@64 ABI: AICPU publishes `&pool.head` device
// addresses into the AICore rotation table, and host/device drain paths rely
// on this layout being byte-stable across builds. Drift here is the kind of
// silent corruption that doesn't trip any test.
static_assert(offsetof(ChipSwimlaneAicpuTaskPool, head) == 0, "ChipSwimlaneAicpuTaskPool::head must be at offset 0");
static_assert(
    offsetof(ChipSwimlaneAicpuTaskPool, free_queue) == 64, "ChipSwimlaneAicpuTaskPool::free_queue must be at offset 64"
);

/**
 * Per-core AICore-written pool.
 *
 *   head:        cache line AICPU writes when rotating; AICore dcci-polls per
 *                task to detect a current_buf_seq bump (= "generation" change).
 *   free_queue:  SPSC ring of recycled ChipSwimlaneAicoreTaskBuffer*; host pushes,
 *                AICPU pops when rotating.
 *
 * AICore records flow through the existing per-thread ready_queue in
 * ChipSwimlaneDataHeader (with ReadyQueueEntry::kind = AicoreTask). This keeps
 * the mgmt-thread drain path uniform with the AICPU buffer paths.
 *
 * Rotation trigger: AICPU counts dispatches per core in the scheduler dispatch
 * path; when a core's count crosses a PLATFORM_AICORE_BUFFER_SIZE boundary,
 * AICPU rotates BEFORE writing the next DATA_MAIN_BASE. The completion-before-
 * dispatch invariant guarantees AICore has FIN'd (and dcci'd out) every record
 * in the old buffer by then. No AICore-side signal is needed — AICPU has full
 * dispatch-count visibility on its own.
 *
 * The AICore-readable rotation channel that AICore's per-task dcci targets is
 * exactly `&pool.head` — AICPU publishes that address into
 * `KernelArgs::chip_swimlane_aicore_rotation_table[block_idx]` during
 * `chip_swimlane_aicpu_init`, and AICore lazy-resolves it via
 * `get_chip_swimlane_aicore_head()`.
 */
struct ChipSwimlaneAicoreTaskPool {
    ChipSwimlaneActiveHead head;       // 64B
    ChipSwimlaneFreeQueue free_queue;  // 128B
} __attribute__((aligned(64)));

static_assert(sizeof(ChipSwimlaneAicoreTaskPool) == 192, "ChipSwimlaneAicoreTaskPool must be 192 bytes");
// ABI lock: `&pool.head` is what AICPU publishes into the rotation_table for
// AICore to dcci. Must stay at offset 0 so AICore can index from KernelArgs.
static_assert(offsetof(ChipSwimlaneAicoreTaskPool, head) == 0, "ChipSwimlaneAicoreTaskPool::head must be at offset 0");
static_assert(
    offsetof(ChipSwimlaneAicoreTaskPool, free_queue) == 64,
    "ChipSwimlaneAicoreTaskPool::free_queue must be at offset 64"
);

// =============================================================================
// ReadyQueueEntry - Queue Entry for Ready Buffers
// =============================================================================

/** Buffer kind for ReadyQueueEntry::kind. uint32_t underlying. */
enum class ChipSwimlaneBufferKind : uint32_t {
    AicpuTask = 0,        // Per-core ChipSwimlaneAicpuTaskBuffer, AICPU writes
    AicpuSchedPhase = 1,  // Per-thread ChipSwimlaneAicpuSchedPhaseBuffer, AICPU writes
    AicpuOrchPhase = 2,   // Per-thread ChipSwimlaneAicpuOrchPhaseBuffer, AICPU writes
    AicoreTask = 3,       // Per-core ChipSwimlaneAicoreTaskBuffer, AICore writes, AICPU enqueues at rotation
};

/**
 * Ready queue entry
 *
 * When a buffer on a core/thread is full, the producer (AICPU for AICPU
 * task / sched-phase / orch-phase, AICPU on behalf of AICore for AicoreTask)
 * pushes this entry. Host memory manager retrieves entries from the queue.
 *
 * The entry carries the hand-off's own identity, not only where the bytes are:
 * `recording_key` identifies the collection owner, `execution_sequence` identifies
 * the device execution when it has an END record, and `record_count` identifies
 * how many records the producer committed. These are captured while it owns the
 * buffer and are written before the tail advance publishes the entry, so a
 * payload the host later cannot read is still attributable. Reading them back
 * out of the buffer is not an alternative — that is exactly the read which
 * fails in the cases this exists for.
 *
 * `recording_key == 0` means "this producer published no identity", the same
 * no-identity sentinel the terminal bank uses.
 *
 * It is NOT a compatibility mechanism. A producer whose build predates these
 * fields leaves these bytes as whatever the storage last held, which may be
 * any value including one that matches an open run. What separates the two is
 * `ChipSwimlaneDataHeader::handoff_schema`: the host reads these fields only
 * from a producer that declared this schema, and treats every other hand-off
 * as carrying no identity. A `static_assert` cannot stand in for that -- two
 * builds can use different layouts or field meanings.
 */
struct ReadyQueueEntry {
    uint32_t core_index;          // Core index (0 ~ num_cores-1), or thread_idx for phase entries
    ChipSwimlaneBufferKind kind;  // Buffer kind discriminator (uint32_t underlying)
    uint64_t buffer_ptr;          // Device pointer to the full buffer
    uint32_t buffer_seq;          // Sequence number for ordering
    uint32_t record_count;        // Records the producer committed in this buffer
    uint64_t recording_key;       // Run that produced them; 0 = no identity published
    uint64_t execution_sequence;  // Device execution boundary, or zero for run-scoped collection.
} __attribute__((aligned(64)));

// A queue slot is one cache line so adjacent producer shards cannot share it.
static_assert(sizeof(ReadyQueueEntry) == 64, "ReadyQueueEntry must be one cache line");
static_assert(alignof(ReadyQueueEntry) == 64, "ReadyQueueEntry must be cache-line aligned");
static_assert(offsetof(ReadyQueueEntry, buffer_ptr) == 8, "ReadyQueueEntry::buffer_ptr offset drift");
static_assert(offsetof(ReadyQueueEntry, buffer_seq) == 16, "ReadyQueueEntry::buffer_seq offset drift");
static_assert(offsetof(ReadyQueueEntry, record_count) == 20, "ReadyQueueEntry::record_count offset drift");
static_assert(offsetof(ReadyQueueEntry, recording_key) == 24, "ReadyQueueEntry::recording_key offset drift");
static_assert(offsetof(ReadyQueueEntry, execution_sequence) == 32, "ReadyQueueEntry execution sequence offset drift");
static_assert(__is_trivially_copyable(ReadyQueueEntry), "ReadyQueueEntry must be memcpy-able");
static_assert(__is_standard_layout(ReadyQueueEntry), "ReadyQueueEntry must be standard-layout");

namespace simpler::dfx {

inline constexpr int64_t kFrequencyPeriodNs = 1'000'000;
inline constexpr int64_t kSlowFrequencyPeriodNs = 10'000'000;

enum class FrequencySource : uint32_t { AiCore, AiCpu, Hbm };

struct DeviceFrequencyPoint {
    uint64_t cycle;
    uint32_t mhz;
    FrequencySource source;
};
static_assert(sizeof(DeviceFrequencyPoint) == 16);
static_assert(__is_trivially_copyable(DeviceFrequencyPoint), "DeviceFrequencyPoint must be memcpy-able");
static_assert(__is_standard_layout(DeviceFrequencyPoint), "DeviceFrequencyPoint must be standard-layout");

// One GM ring per Chip. The two samplers serialize only the append.
// Reserve before touching a slot so a delayed Host reader can detect overwrite.
struct FrequencyRing {
    static constexpr uint64_t capacity = 65536;
    static constexpr unsigned count_bits = 17;
    static_assert(capacity < (1ULL << count_bits));
    uint64_t cursor;
    int32_t cpu;
    int32_t callback;  // Chosen by the A5 entry gate for this execution only.
    DeviceFrequencyPoint samples[capacity];

    void push(DeviceFrequencyPoint point) {
        const auto pos = cursor;
        __atomic_store_n(&cursor, pos + 1, __ATOMIC_RELAXED);
        wmb();
        samples[pos % capacity] = point;
    }

    // The ChipSwimlane END resource carries the exclusive end and length.
    // The range includes idle samples since the preceding END.
    uint64_t seal(uint64_t begin) const {
        const auto count = cursor - begin;
        return (cursor << count_bits) | (count > capacity ? capacity : count);
    }
};
static_assert(offsetof(FrequencyRing, samples) == 16, "FrequencyRing::samples offset drift");
static_assert(__is_trivially_copyable(FrequencyRing), "FrequencyRing must be memcpy-able");
static_assert(__is_standard_layout(FrequencyRing), "FrequencyRing must be standard-layout");

}  // namespace simpler::dfx

// =============================================================================
// ChipSwimlaneDataHeader - Fixed Header
// =============================================================================

/**
 * Performance data fixed header
 *
 * Located at the start of shared memory, contains:
 * 1. Per-thread ready queues (FIFO Circular Buffers)
 * 2. Metadata (core count)
 *
 * Ready queue design:
 * - Per-thread queues: Avoid lock contention between AICPU threads
 * - Capacity per queue: PLATFORM_PROF_READYQUEUE_SIZE (full capacity for each thread)
 * - Implementation: Circular Buffer
 * - Producer: AICPU thread (adds full buffers to its own queue)
 * - Consumer: Host memory manager thread (reads from all queues)
 * - Queue empty: head == tail
 * - Queue full: (tail + 1) % capacity == head
 */
struct ChipSwimlaneDataHeader {
    // Per-thread ready queues (FIFO Circular Buffers)
    // Each AICPU thread has its own queue to avoid lock contention
    ReadyQueueEntry queues[PLATFORM_MAX_AICPU_THREADS][PLATFORM_PROF_READYQUEUE_SIZE];
    volatile uint32_t queue_heads[PLATFORM_MAX_AICPU_THREADS];  // Consumer read positions (Host modifies)
    volatile uint32_t queue_tails[PLATFORM_MAX_AICPU_THREADS];  // Producer write positions (AICPU modifies)

    // Metadata (Host initializes, Device read-only)
    uint32_t num_cores;            // Actual number of cores launched
    uint32_t chip_swimlane_level;  // Initial pool level; per-run level is in the Runtime descriptor.

    // Phase profiling metadata (AICPU writes in chip_swimlane_aicpu_init_phase;
    // Host reads at drain time). Both counts == 0 means phase profiling was not
    // initialized. Gated by chip_swimlane_level >= SCHED_PHASES at write time.
    // num_sched_phase_threads counts the active scheduler threads (sched-phase
    // pools are per scheduler thread, indexed by thread id). Orchestration is
    // single-threaded, so orch-phase is a single instance: num_orch_phase_threads
    // == 1 and records land in orch pool ordinal 0 (dep_gen / scope_stats style),
    // regardless of which AICPU thread the orchestrator runs on.
    uint32_t num_sched_phase_threads;           // Number of sched-phase pools the AICPU initialized
    uint32_t num_orch_phase_threads;            // Number of orch-phase pools the AICPU initialized
    uint32_t num_phase_cores;                   // Number of valid entries in core_to_thread (0 = unset)
    int8_t core_to_thread[PLATFORM_MAX_CORES];  // core_id → scheduler thread index (-1 = unassigned)

    /**
     * Which hand-off schema the producer in this region writes.
     *
     * Host zeroes the region at allocation and the AICPU stamps this at init,
     * so the host can tell a producer that publishes `ReadyQueueEntry`'s
     * identity fields from one whose build predates them and leaves those bytes
     * as whatever the storage last held. Without it the host would have to read
     * an unknown value as a run id.
     *
     * The host refuses to trust `recording_key` / `record_count` unless this equals
     * `kChipSwimlaneHandoffSchema`, so a mixed pair degrades to "no identity
     * published" and says so, instead of attributing records by accident.
     *
     * Stamped, with a write barrier, before the producer publishes its first
     * ready entry. That order is load-bearing on the host: it reads this field
     * only after it has observed an entry, so an answer of "not this schema"
     * can only mean a producer that does not declare it, never one that had not
     * yet initialized.
     */
    uint32_t handoff_schema;
    uint64_t frequency_ring;  // Optional GM allocation, outside the periodically mirrored region.

} __attribute__((aligned(64)));

/**
 * Bumped whenever the ready-entry layout or field semantics change.
 */
constexpr uint32_t kChipSwimlaneHandoffSchema = 2;

// ABI lock for the merged header. The phase metadata fields and the
// core_to_thread[] array are read by both host and AICPU .so's; silent
// layout drift between them is undetectable at runtime (no magic gate
// anymore). Mirrors the pool-layout asserts in #939.
static_assert(
    offsetof(ChipSwimlaneDataHeader, num_sched_phase_threads) ==
        offsetof(ChipSwimlaneDataHeader, chip_swimlane_level) + sizeof(uint32_t),
    "ChipSwimlaneDataHeader: num_sched_phase_threads must follow chip_swimlane_level"
);
static_assert(
    offsetof(ChipSwimlaneDataHeader, num_orch_phase_threads) ==
        offsetof(ChipSwimlaneDataHeader, num_sched_phase_threads) + sizeof(uint32_t),
    "ChipSwimlaneDataHeader: num_orch_phase_threads must follow num_sched_phase_threads"
);
static_assert(
    offsetof(ChipSwimlaneDataHeader, core_to_thread) ==
        offsetof(ChipSwimlaneDataHeader, num_phase_cores) + sizeof(uint32_t),
    "ChipSwimlaneDataHeader: core_to_thread[] must follow num_phase_cores"
);
static_assert(__is_trivially_copyable(ChipSwimlaneDataHeader), "ChipSwimlaneDataHeader must be memcpy-able");
static_assert(__is_standard_layout(ChipSwimlaneDataHeader), "ChipSwimlaneDataHeader must be standard-layout");
static_assert(
    offsetof(ChipSwimlaneDataHeader, frequency_ring) ==
        (offsetof(ChipSwimlaneDataHeader, handoff_schema) + sizeof(uint32_t) + 7) / 8 * 8,
    "ChipSwimlaneDataHeader: frequency_ring must follow handoff_schema at the next 8-byte boundary"
);
static_assert(sizeof(ChipSwimlaneDataHeader) % 64 == 0, "ChipSwimlaneDataHeader must be 64-byte aligned");

// =============================================================================
// AICPU Phase Profiling - Scheduler and Orchestrator Records
// =============================================================================
//
// Two record types route through two distinct BufferKinds (AicpuSchedPhase /
// AicpuOrchPhase) into two distinct per-thread pool arrays. Each side carries
// only the fields it actually uses — no union, no magic phase_id range gate
// at parse time.
//
// Sched records: one per work-emitting phase per scheduler loop iteration.
//   Idle iterations do not emit; host tooling reconstructs idle spans from
//   gaps between consecutive sched records on the same thread
//   (see swimlane_converter.py / sched_overhead_analysis.py).
//
// Orch records: one per submit_task() / alloc_tensors() call captures the
//   entire submit's [start, end] wall-clock window. Per-sub-step cycle
//   splits live in the device cold-path log as cumulative counters
//   (`g_orch_*_cycle`) — they answer "which sub-step dominates overall";
//   the per-submit envelope answers "which submit was slow".

/**
 * AICPU orchestrator phase record (32 bytes).
 *
 * One record per submit. No kind field — only one orch event type exists
 * (per-submit envelope); if a second is ever needed, add a kind field then.
 */
struct ChipSwimlaneAicpuOrchPhaseRecord {
    uint64_t start_time;  // Submit start timestamp
    uint64_t end_time;    // Submit end timestamp
    TaskId task_id;       // identity, in the minting runtime's layout
    uint32_t submit_idx;  // Monotonic submit counter
    uint32_t _pad;        // 32B alignment padding
};
static_assert(sizeof(ChipSwimlaneAicpuOrchPhaseRecord) == 32, "ChipSwimlaneAicpuOrchPhaseRecord layout drift");

/**
 * Host phase record (40 bytes).
 *
 * One record per timed host operation on host_build_graph's prepare path —
 * both the bind stage's segments and the host orchestrator's submit-level
 * operations, distinguished by `kind`. Timestamps are host monotonic
 * nanoseconds, the clock the `[STRACE]` host spans use, so records and spans
 * read against each other with no alignment step.
 *
 * `payload` is kind-discriminated: a task id for the kinds that submit a task
 * (see host_phase_kind_submits_task), otherwise a per-kind detail count such as
 * a byte or sub-task count. Readers must consult `kind` before interpreting it.
 */
struct HostPhaseRecord {
    uint64_t start_ns;
    uint64_t end_ns;
    uint64_t payload;
    uint32_t kind;       // HostPhaseKind
    uint32_t index;      // submit_idx for orchestrator operations, 0 for bind segments
    uint32_t thread_id;  // OS tid when available, stable producer id otherwise
    uint32_t _pad;
};
static_assert(sizeof(HostPhaseRecord) == 40, "HostPhaseRecord layout drift");

/**
 * What one HostPhaseRecord measured — the kinds themselves live in
 * common/host_phase_kind.h, so the AICPU build and the orchestration .so can name
 * them without taking this header's dependencies. The predicates below are
 * host-only and stay here.
 */

/**
 * Whether this kind ends with a task submitted to the runtime, i.e. whether its
 * record's `payload` is a task id and whether it counts towards the bind's
 * total_tasks. The three that do are what a per-submit consumer sees; the rest
 * are sub-operations of a submit, or bind work with no task at all.
 */
inline bool host_phase_kind_submits_task(HostPhaseKind kind) {
    return kind == HostPhaseKind::OrchSubmitTask || kind == HostPhaseKind::OrchAllocTensors ||
           kind == HostPhaseKind::OrchGraphSubmit;
}

/**
 * Whether this kind is a host-to-device transfer, i.e. host work that has to
 * finish before the device can start on what it produced.
 *
 * These are the bind segments a device timeline can say something about: drawn
 * beside the device lanes they show the handover, where the rest of the bind
 * stage is host-only setup with no device counterpart.
 */
inline bool host_phase_kind_is_device_upload(HostPhaseKind kind) { return kind == HostPhaseKind::BindArenaH2d; }

/**
 * Whether a kind's `detail` is a quantity, i.e. whether summing it across a bind
 * means anything.
 *
 * Most kinds put in `detail` the identity of what their interval measured — a
 * task id, a Graph key, the submission index — and a sum over identities is a
 * number no reader can act on. Only the kinds that carry a count get the summed
 * column in the breakdown; the rest print their count and total alone.
 */
inline bool host_phase_kind_detail_is_quantity(HostPhaseKind kind) {
    return kind == HostPhaseKind::OrchBuildGraphImage || kind == HostPhaseKind::OrchRecordingWait;
}

inline const char *host_phase_kind_name(HostPhaseKind kind) {
    switch (kind) {
    case HostPhaseKind::BindArgs:
        return "args";
    case HostPhaseKind::BindArenaBuild:
        return "arena_build";
    case HostPhaseKind::BindStaticArena:
        return "static_arena";
    case HostPhaseKind::BindGmHeap:
        return "gm_heap";
    case HostPhaseKind::BindSharedMem:
        return "shared_mem";
    case HostPhaseKind::BindRuntimeInit:
        return "runtime_init";
    case HostPhaseKind::BindHostOrch:
        return "host_orch";
    case HostPhaseKind::BindGraphPack:
        return "graph_pack";
    case HostPhaseKind::BindArenaH2d:
        return "arena_h2d";
    case HostPhaseKind::BindHostViewClose:
        return "host_view_close";
    case HostPhaseKind::BindImageStage:
        return "image_stage";
    case HostPhaseKind::OrchSubmitTask:
        return "submit_task";
    case HostPhaseKind::OrchAllocTensors:
        return "alloc_tensors";
    case HostPhaseKind::OrchRecordSubTask:
        return "record_sub_task";
    case HostPhaseKind::OrchGraphSubmit:
        return "graph_submit";
    case HostPhaseKind::OrchBuildGraphImage:
        return "build_graph_image";
    case HostPhaseKind::OrchGraphBegin:
        return "graph_begin";
    case HostPhaseKind::OrchRecordingWait:
        return "recording_wait";
    case HostPhaseKind::OrchGraphCommit:
        return "graph_commit";
    case HostPhaseKind::OrchSubmitAdmit:
        return "submit_admit";
    case HostPhaseKind::OrchRecordHandoff:
        return "record_handoff";
    case HostPhaseKind::OrchGeneratedArgs:
        return "generated_args";
    case HostPhaseKind::Count:
        break;
    }
    return "unknown";
}

constexpr int PLATFORM_PHASE_RECORDS_PER_THREAD = 16384;  // 1 MiB per sched thread, 512 KiB per orch thread

// Fixed-size phase record buffers. Same TypedBuffer template as the task
// buffers — keeps the drain machinery uniform.
using ChipSwimlaneAicpuSchedPhaseBuffer =
    TypedBuffer<ChipSwimlaneAicpuSchedPhaseRecord, PLATFORM_PHASE_RECORDS_PER_THREAD>;
using ChipSwimlaneAicpuOrchPhaseBuffer =
    TypedBuffer<ChipSwimlaneAicpuOrchPhaseRecord, PLATFORM_PHASE_RECORDS_PER_THREAD>;

// Sched and orch phase pools share the same head+free_queue layout as
// AicpuTaskPool; the buffer payload type differs but the pool plumbing is
// identical. Aliasing keeps the drain machinery polymorphic.
using ChipSwimlaneAicpuSchedPhasePool = ChipSwimlaneAicpuTaskPool;
using ChipSwimlaneAicpuOrchPhasePool = ChipSwimlaneAicpuTaskPool;

// The host phase pool holds the same fixed-size record buffers over host DDR
// instead of device shared memory, but not the head + free_queue plumbing: those
// exist so a single device producer can hand filled buffers to a host reader
// mid-run, and the host pool has many concurrent producers and one reader that
// only ever looks after the bind is closed. It is defined in
// host/host_phase_records.h, which owns that host-only shape; the buffers are
// smaller and fewer than a device thread's because a producer emits hundreds of
// records per bind rather than tens of thousands (see
// PLATFORM_HOST_PHASE_RECORDS_PER_BUFFER).
using HostPhaseRecordBuffer = TypedBuffer<HostPhaseRecord, PLATFORM_HOST_PHASE_RECORDS_PER_BUFFER>;

// =============================================================================
// Helper Functions - Memory Layout
// =============================================================================

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Calculate total memory size for performance data (buffer states only, no buffers)
 *
 * Formula: Total size = Fixed header + Dynamic tail
 *                     = sizeof(ChipSwimlaneDataHeader) + num_cores × sizeof(ChipSwimlaneAicpuTaskPool)
 *
 * @param num_cores Number of cores (block_dim × PLATFORM_CORES_PER_BLOCKDIM)
 * @return Total bytes for header + buffer states
 */
inline size_t calc_perf_data_size(int num_cores) {
    return sizeof(ChipSwimlaneDataHeader) + num_cores * sizeof(ChipSwimlaneAicpuTaskPool);
}

/**
 * Get header pointer
 *
 * @param base_ptr Shared memory base address (device_ptr or host_ptr)
 * @return ChipSwimlaneDataHeader pointer
 */
inline ChipSwimlaneDataHeader *get_chip_swimlane_header(void *base_ptr) {
    return reinterpret_cast<ChipSwimlaneDataHeader *>(base_ptr);
}

/**
 * Get ChipSwimlaneAicpuTaskPool array start address
 *
 * @param base_ptr Shared memory base address
 * @return ChipSwimlaneAicpuTaskPool array pointer
 */
inline ChipSwimlaneAicpuTaskPool *get_perf_buffer_states(void *base_ptr) {
    return reinterpret_cast<ChipSwimlaneAicpuTaskPool *>(
        reinterpret_cast<char *>(base_ptr) + sizeof(ChipSwimlaneDataHeader)
    );
}

/**
 * Get ChipSwimlaneAicpuTaskPool for specified core
 *
 * @param base_ptr Shared memory base address
 * @param core_index Core index (0 ~ num_cores-1)
 * @return ChipSwimlaneAicpuTaskPool pointer
 */
inline ChipSwimlaneAicpuTaskPool *get_perf_buffer_state(void *base_ptr, int core_index) {
    return &get_perf_buffer_states(base_ptr)[core_index];
}

/**
 * Calculate total memory size including AICore states and both phase
 * profiling regions (buffer states only, not the record payloads themselves).
 *
 * Layout (after the fixed ChipSwimlaneDataHeader, which carries the phase
 * metadata fields):
 *   [ChipSwimlaneAicpuTaskPool       × PLATFORM_MAX_CORES]
 *   [ChipSwimlaneAicoreTaskPool      × PLATFORM_MAX_CORES]
 *   [ChipSwimlaneAicpuSchedPhasePool × PLATFORM_MAX_AICPU_THREADS]
 *   [ChipSwimlaneAicpuOrchPhasePool  × PLATFORM_MAX_AICPU_THREADS]
 *   [pad to 64B]
 *   [ChipSwimlaneRunTerminal × PLATFORM_RUN_TERMINAL_PRODUCERS × BANKS]
 *
 * Every array is dimensioned by a platform maximum, not by the run. The host
 * and the AICPU both address this region, and each used to supply its own core
 * count to locate the arrays — the host the run's, the device its worker_count.
 * A single basis they cannot disagree about is the point: the pool *states* are
 * a fixed grid, and only the record buffers hanging off them are allocated per
 * run. header->num_cores therefore still means "cores this run uses" and is not
 * an addressing input.
 *
 * @return Total bytes needed for header + all buffer states
 */
inline size_t calc_perf_data_size_before_run_terminals() {
    return calc_perf_data_size(PLATFORM_MAX_CORES) + PLATFORM_MAX_CORES * sizeof(ChipSwimlaneAicoreTaskPool) +
           PLATFORM_MAX_AICPU_THREADS * sizeof(ChipSwimlaneAicpuSchedPhasePool) +
           PLATFORM_MAX_AICPU_THREADS * sizeof(ChipSwimlaneAicpuOrchPhasePool);
}

// Smallest byte offset the terminal bank array may start at: past everything
// before it, with no alignment assumption of its own. The array's actual start
// is the next cache line at or after `base + this`, computed on the absolute
// address by `get_run_terminal_bank` — rounding the offset alone would only
// line up the entries if the region base were itself line-aligned, which no
// allocator on either side of this promises.
inline size_t run_terminal_min_offset() { return calc_perf_data_size_before_run_terminals(); }

inline size_t calc_perf_data_size_with_phases() {
    // The 63 bytes are the alignment slack the accessor may consume.
    return run_terminal_min_offset() + 63 +
           static_cast<size_t>(PLATFORM_RUN_TERMINAL_BANKS) * calc_run_terminal_bank_size();
}

/**
 * Get ChipSwimlaneAicoreTaskPool array start address (located immediately
 * after the ChipSwimlaneAicpuTaskPool array).
 */
inline ChipSwimlaneAicoreTaskPool *get_aicore_buffer_states(void *base_ptr) {
    return reinterpret_cast<ChipSwimlaneAicoreTaskPool *>(
        reinterpret_cast<char *>(base_ptr) + calc_perf_data_size(PLATFORM_MAX_CORES)
    );
}

inline ChipSwimlaneAicoreTaskPool *get_aicore_buffer_state(void *base_ptr, int core_index) {
    return &get_aicore_buffer_states(base_ptr)[core_index];
}

/**
 * Get ChipSwimlaneAicpuSchedPhasePool array start address (located immediately
 * after the ChipSwimlaneAicoreTaskPool array).
 */
inline ChipSwimlaneAicpuSchedPhasePool *get_sched_phase_buffer_states(void *base_ptr) {
    return reinterpret_cast<ChipSwimlaneAicpuSchedPhasePool *>(
        reinterpret_cast<char *>(base_ptr) + calc_perf_data_size(PLATFORM_MAX_CORES) +
        PLATFORM_MAX_CORES * sizeof(ChipSwimlaneAicoreTaskPool)
    );
}

inline ChipSwimlaneAicpuSchedPhasePool *get_sched_phase_buffer_state(void *base_ptr, int thread_idx) {
    return &get_sched_phase_buffer_states(base_ptr)[thread_idx];
}

/**
 * Get ChipSwimlaneAicpuOrchPhasePool array start address (located immediately
 * after the ChipSwimlaneAicpuSchedPhasePool array).
 *
 * Layout stride is fixed at `PLATFORM_MAX_AICPU_THREADS`, NOT the runtime
 * `num_sched_phase_threads` count. The host pre-allocates both phase pool
 * arrays at the platform max because it doesn't know the actual AICPU
 * thread count at shm-alloc time; AICPU later picks a smaller count for
 * iteration. The OFFSET must match the host's alloc layout (max), not
 * AICPU's iteration count (actual) — otherwise AICPU reads the orch array
 * from inside the (still allocated) sched array tail, corrupting both.
 */
inline ChipSwimlaneAicpuOrchPhasePool *get_orch_phase_buffer_states(void *base_ptr) {
    return reinterpret_cast<ChipSwimlaneAicpuOrchPhasePool *>(
        reinterpret_cast<char *>(get_sched_phase_buffer_states(base_ptr)) +
        PLATFORM_MAX_AICPU_THREADS * sizeof(ChipSwimlaneAicpuSchedPhasePool)
    );
}

inline ChipSwimlaneAicpuOrchPhasePool *get_orch_phase_buffer_state(void *base_ptr, int thread_idx) {
    return &get_orch_phase_buffer_states(base_ptr)[thread_idx];
}

/**
 * First terminal entry of one retained bank.
 *
 * The host resolves this for the run's actual pipeline slot and hands the
 * device pointer over in KernelArgs; the device never derives a bank from a
 * slot it does not have.
 */
inline ChipSwimlaneRunTerminal *get_run_terminal_bank(void *base_ptr, int bank_index) {
    // Aligned on the absolute address, not on the offset: the flush that
    // publishes an entry writes back whole cache lines, so an entry straddling a
    // line boundary would let one producer's flush restore a stale copy of its
    // neighbour's. A bank's size is a whole number of lines, so aligning the
    // array start aligns every entry.
    const uintptr_t unaligned = reinterpret_cast<uintptr_t>(base_ptr) + run_terminal_min_offset();
    const uintptr_t array_start = (unaligned + 63) & ~static_cast<uintptr_t>(63);
    return reinterpret_cast<ChipSwimlaneRunTerminal *>(
        array_start + static_cast<size_t>(bank_index) * calc_run_terminal_bank_size()
    );
}

inline ChipSwimlaneRunTerminal *get_run_terminal(ChipSwimlaneRunTerminal *bank, int producer_index) {
    return &bank[producer_index];
}

#ifdef __cplusplus
}
#endif
