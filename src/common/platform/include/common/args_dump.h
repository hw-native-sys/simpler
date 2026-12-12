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
 * @file args_dump.h
 * @brief Args dump data structures for device-to-host tensor collection
 *
 * Independent shared memory region for capturing per-task tensor I/O.
 * Fully decoupled from profiling — uses its own ready queues, buffer states,
 * and memory manager thread.
 *
 * Memory layout (allocated only when enable_dump_args=true):
 * ┌─────────────────────────────────────────────────────────────┐
 * │ DumpDataHeader (fixed header)                               │
 * │  - Per-thread ready queues (circular FIFOs)                 │
 * │  - Metadata (num_dump_threads, config)                      │
 * ├─────────────────────────────────────────────────────────────┤
 * │ DumpBufferState[0] (Thread 0)                               │
 * │  - free_queue: SPSC queue of DumpMetaBuffer addresses       │
 * │  - current_buf_ptr, arena_base, arena_write_offset          │
 * ├─────────────────────────────────────────────────────────────┤
 * │ DumpBufferState[1] (Thread 1)                               │
 * ├─────────────────────────────────────────────────────────────┤
 * │ ...                                                         │
 * └─────────────────────────────────────────────────────────────┘
 *
 * Per-thread payload arenas are separate allocations. DumpMetaBuffers are
 * allocated by the host and pushed into per-thread free_queues. Platform-
 * specific host/device copy mechanics live outside these shared structures.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/args_dump_task_metadata.h"
#include "common/platform_config.h"
// The owning runtime's task handle. Each runtime has its own TaskId in its own
// namespace, and the include path resolves this bare name to whichever runtime is
// being built: src/common/<runtime> is on that build's include path, and reaching
// both headers from one scope is a compile error rather than a silent pick.
#include "task_id.h"

// =============================================================================
// Constants
// =============================================================================

constexpr uint32_t ARGS_DUMP_MAGIC = 0x44554D50;  // "DUMP"

// =============================================================================
// ArgsDumpRole - Formal kernel signature direction
// =============================================================================

enum class ArgsDumpRole : uint8_t {
    INPUT = 0,
    OUTPUT = 1,
    INOUT = 2,
};

// =============================================================================
// ArgsDumpStage - When the tensor was captured
// =============================================================================

enum class ArgsDumpStage : uint8_t {
    BEFORE_DISPATCH = 0,
    AFTER_COMPLETION = 1,
};

enum class ArgsDumpKind : uint8_t {
    TENSOR = 0,
    SCALAR = 1,
};

// Max kernel ids a record carries: one per active subtask of a task (its mix
// membership). Must equal the runtime's SUBTASK_SLOT_COUNT (1C2V => 3);
// can't reference it here (platform layer doesn't include the tmap+ring runtime
// header), so a static_assert in dump_args_for_task ties the two together.
constexpr uint8_t ARGS_DUMP_MAX_FUNC_IDS = 3;

// =============================================================================
// ArgsDumpRecord - Single Args Dump Entry (128B = 2 cache lines)
// =============================================================================

/**
 * Per-tensor metadata + payload reference.
 *
 * Cache line 1 (64B): identifiers, payload location, compact scalar metadata
 * Cache line 2 (64B): strides and shapes
 */
struct alignas(64) ArgsDumpRecord {
    // === Cache line 1 (64B) ===
    TaskId task_id;                             // Identity, in the minting runtime's layout
    uint8_t role;                               // ArgsDumpRole (formal callable signature)
    uint8_t stage;                              // ArgsDumpStage (before/after execution)
    uint8_t ndims;                              // Number of dimensions
    uint32_t arg_index;                         // Position in the callable signature
    uint8_t dtype;                              // DataType raw enum value
    uint8_t truncated;                          // 1 if payload was truncated (tensor > arena capacity)
    uint8_t is_contiguous;                      // 1 when source view is already PyTorch-contiguous
    uint8_t pad0_align;                         // Explicit alignment before 64-bit payload offsets
    uint64_t payload_offset;                    // Monotonic byte offset into thread arena
    uint64_t payload_size;                      // Bytes actually copied (may be < full tensor bytes)
    uint64_t scalar_value;                      // Valid when kind == ArgsDumpKind::SCALAR
    uint8_t kind;                               // ArgsDumpKind
    uint8_t flags;                              // ARGS_DUMP_RECORD_FLAG_*
    uint16_t func_ids[ARGS_DUMP_MAX_FUNC_IDS];  // active subtask kernel ids (task's mix set); 0xFFFF unknown
    uint8_t func_count;                         // number of valid entries in func_ids
    uint8_t pad0[7];                            // keep cache line 1 = 64B (6 + 1 + 7 = 14)

    // === Cache line 2 (64B) — strided view descriptor ===
    // start_offset placed first for 8B alignment without padding gaps; total = 8 + 20 + 20 = 48B.
    uint64_t start_offset;                     // 1D ELEMENT offset of the view origin
    uint32_t strides[PLATFORM_DUMP_MAX_DIMS];  // Element stride per dimension (strictly > 0, type-enforced)
    uint32_t shapes[PLATFORM_DUMP_MAX_DIMS];   // Current view shape
} __attribute__((aligned(64)));

static_assert(sizeof(ArgsDumpRecord) == 128, "ArgsDumpRecord must be 128 bytes (2 cache lines)");
static_assert(
    offsetof(ArgsDumpRecord, start_offset) == 64, "ArgsDumpRecord::start_offset must start at cache-line 2 (offset 64)"
);

// =============================================================================
// DumpMetaBuffer - Fixed-Size Record Buffer
// =============================================================================

/**
 * Fixed-size dump record buffer.
 * Capacity: PLATFORM_DUMP_RECORDS_PER_BUFFER
 * Allocated by host, pushed into per-thread free_queue.
 */
struct DumpMetaBuffer {
    ArgsDumpRecord records[PLATFORM_DUMP_RECORDS_PER_BUFFER];
    volatile uint32_t count;  // Current record count
    uint32_t pad_align;       // Aligns run_epoch to 8 B

    // Which run produced these records. AICPU stamps it when it acquires the
    // buffer, so it is fixed before the first record lands; the AICPU thread
    // that acquired the buffer is its only reader until the ready queue
    // publishes it, so no barrier is needed between the stamp and the
    // acquisition. It has to be copied out with the records: the pool reuses
    // this storage, and a later run re-stamps it in place, so a host copy that
    // pointed back here would report the wrong run.
    //
    // Payload bytes need no identity of their own — `arena_write_offset` is a
    // monotonic cursor the host never resets, so a record's `payload_offset`
    // stays unique across runs and its identity is the record's.
    volatile uint64_t run_epoch;  // 0 when the producer had no run identity
    volatile uint32_t local_seq;  // Buffer's position within its own run
    uint64_t execution_sequence;
} __attribute__((aligned(64)));

// Identity lives in the alignment tail `count` already had, so the buffer does
// not grow — device memory here is per dump thread and this struct is 32 KB.
static_assert(
    sizeof(DumpMetaBuffer) == sizeof(ArgsDumpRecord) * PLATFORM_DUMP_RECORDS_PER_BUFFER + 64,
    "run identity grew DumpMetaBuffer past its former alignment tail"
);
static_assert(offsetof(DumpMetaBuffer, records) == 0, "DumpMetaBuffer::records must stay first");

// =============================================================================
// DumpFreeQueue - SPSC Lock-Free Queue for Free Buffers
// =============================================================================

/**
 * Single Producer Single Consumer (SPSC) lock-free queue.
 * Same layout and semantics as PerfFreeQueue, separate type for decoupling.
 *
 * Producer: Host (DumpMemoryManager thread) pushes recycled/new buffers
 * Consumer: Device (AICPU thread) pops buffers when switching
 */
struct DumpFreeQueue {
    volatile uint64_t buffer_ptrs[PLATFORM_DUMP_SLOT_COUNT];
    volatile uint32_t head;  // Consumer read position (Device increments)
    volatile uint32_t tail;  // Producer write position (Host increments)
    uint32_t pad[22];        // Pad to 128 bytes (40 + 88 = 128)
} __attribute__((aligned(64)));

static_assert(sizeof(DumpFreeQueue) == 128, "DumpFreeQueue must be 128 bytes");

// =============================================================================
// DumpBufferState - Per-Thread Buffer State
// =============================================================================

/**
 * Per-thread buffer management state.
 *
 * Writers:
 * - free_queue.tail: Host writes (pushes new buffers)
 * - free_queue.head: Device writes (pops buffers)
 * - current_buf_ptr: Device writes (after pop), Host reads (for flush/collect)
 * - current_buf_seq: Device writes (monotonic counter)
 * - arena_write_offset: Device writes (monotonic), Host reads to size the arena snapshot
 * - published_payload_count: Device counts payload records committed to the ready queue
 * - completed_payload_count: Host acknowledges payloads after writer completion
 * - dropped_record_count: Device writes (lifetime records lost before host export)
 * - run_published_payload_base: Device snapshots the lifetime payload cursor at init
 * - run_dropped_record_count: Device counts losses for this invocation
 * - run_epoch: Device publishes the initialized baseline identity before dispatch
 */
struct DumpBufferState {
    DumpFreeQueue free_queue;                   // SPSC queue of free DumpMetaBuffer addresses
    volatile uint64_t current_buf_ptr;          // Current active DumpMetaBuffer (0 = none)
    volatile uint32_t current_buf_seq;          // Sequence number for ordering
    uint32_t pad0;                              // Alignment
    volatile uint64_t arena_base;               // Device pointer to this thread's arena
    volatile uint64_t arena_size;               // Arena size in bytes
    volatile uint64_t arena_write_offset;       // Monotonic write cursor (host computes % arena_size)
    volatile uint64_t published_payload_count;  // Payload records committed to the ready queue
    volatile uint64_t completed_payload_count;  // Host-acknowledged published payload count
    volatile uint32_t dropped_record_count;     // Records dropped before host export
    uint32_t pad1;
    volatile uint64_t run_published_payload_base;  // Lifetime payload cursor at invocation init
    volatile uint32_t run_dropped_record_count;    // Losses in this invocation
    uint32_t pad2;
    volatile uint64_t run_epoch;  // Initialized invocation identity
    uint8_t pad3[40];             // Pad to 256 bytes (216 + 40)
} __attribute__((aligned(64)));

static_assert(
    std::is_standard_layout_v<DumpBufferState> && std::is_trivially_copyable_v<DumpBufferState>,
    "DumpBufferState must support raw host/device copies"
);
static_assert(sizeof(DumpBufferState) == 256, "DumpBufferState must be 256 bytes");
static_assert(offsetof(DumpBufferState, current_buf_ptr) == 128, "DumpBufferState current_buf_ptr offset changed");
static_assert(offsetof(DumpBufferState, arena_base) == 144, "DumpBufferState arena_base offset changed");
static_assert(offsetof(DumpBufferState, completed_payload_count) == 176, "completed payload offset changed");
static_assert(offsetof(DumpBufferState, dropped_record_count) == 184, "dropped record offset changed");
static_assert(offsetof(DumpBufferState, run_published_payload_base) == 192, "run baseline offset changed");
static_assert(offsetof(DumpBufferState, run_epoch) == 208, "run epoch offset changed");

// =============================================================================
// DumpReadyQueueEntry - Ready Queue Entry
// =============================================================================

/**
 * When a DumpMetaBuffer is full, AICPU adds this entry to the thread's ready queue.
 * Host memory manager retrieves entries and processes them.
 */
struct DumpReadyQueueEntry {
    uint32_t thread_index;  // Thread index (0 ~ num_dump_threads-1)
    uint32_t pad0;
    uint64_t buffer_ptr;  // Device pointer to the full DumpMetaBuffer
    uint32_t buffer_seq;  // Sequence number for ordering
    uint32_t record_count;
    uint64_t recording_key;
    uint64_t execution_sequence;
} __attribute__((aligned(64)));

static_assert(sizeof(DumpReadyQueueEntry) == 64, "DumpReadyQueueEntry must occupy one cache line");

// =============================================================================
// DumpDataHeader - Fixed Header
// =============================================================================

/**
 * Dump data fixed header, located at the start of dump shared memory.
 *
 * Contains:
 * 1. Per-thread ready queues (circular FIFOs) — one per AICPU thread
 * 2. Metadata (thread count, config)
 *
 * Ready queue design mirrors PerfDataHeader but is independent:
 * - Per-thread queues avoid lock contention
 * - Producer: AICPU thread (adds full DumpMetaBuffers)
 * - Consumer: Host DumpMemoryManager thread
 * - Queue empty: head == tail
 * - Queue full: (tail + 1) % capacity == head
 */

// Args-dump mode. Carried in DumpDataHeader so the AICPU can latch the mode
// before any task is dispatched.
//
// This is two independent choices, not a severity dial: which tasks and args
// reach the JSON manifest, and which of those also write payload bytes into
// args.bin. Payload is always a subset of manifest, so three combinations
// exist:
//
//   value           manifest                 payload
//   1 PARTIAL       Arg::dump()-marked only  the same marked args
//   2 HYBRID        every task               Arg::dump()-marked args only
//   3 FULL          every task               every arg
//
// The values are assigned so that a higher one is a strict superset of a lower
// one, which is what makes an ordinal comparison meaningful here. A mode added
// later that is not a superset must not simply take the next number.
enum class DumpArgsLevel : uint32_t {
    OFF = 0,
    PARTIAL = 1,
    HYBRID = 2,
    FULL = 3,
};

struct DumpDataHeader {
    // Per-thread ready queues
    DumpReadyQueueEntry queues[PLATFORM_MAX_AICPU_THREADS][PLATFORM_DUMP_READYQUEUE_SIZE];
    volatile uint32_t queue_heads[PLATFORM_MAX_AICPU_THREADS];  // Host reads (consumer)
    volatile uint32_t queue_tails[PLATFORM_MAX_AICPU_THREADS];  // AICPU writes (producer)

    // Metadata (Host initializes, Device reads)
    uint32_t num_dump_threads;
    uint32_t records_per_buffer;
    uint64_t arena_size_per_thread;
    uint32_t magic;
    uint32_t reserved;
} __attribute__((aligned(64)));

// =============================================================================
// ArgsDumpInfo - Lightweight Info Struct (passed from runtime to platform API)
// =============================================================================

/**
 * Caller fills this struct from runtime-specific tensor types.
 * Platform layer is agnostic to runtime-specific types (ChipTensor, TaskPayload, etc.).
 */
struct ArgsDumpInfo {
    TaskId task_id;
    ArgsDumpRole role;
    ArgsDumpStage stage;
    uint8_t dtype;
    uint8_t ndims;
    uint32_t arg_index;
    uint64_t buffer_addr;
    uint64_t scalar_value;
    int32_t func_ids[ARGS_DUMP_MAX_FUNC_IDS];  // active subtask kernel ids; -1 unknown
    int32_t func_count;
    uint8_t kind;
    uint8_t flags;
    uint8_t capture_payload;
    uint8_t pad[5];
    uint64_t start_offset;                     // 1D ELEMENT offset of the view origin
    uint32_t shapes[PLATFORM_DUMP_MAX_DIMS];   // Current view shape
    uint32_t strides[PLATFORM_DUMP_MAX_DIMS];  // Element stride per dimension (strictly > 0, type-enforced)
};

// =============================================================================
// Helper Functions - Memory Layout
// =============================================================================

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Calculate total memory size for dump header + buffer states.
 *
 * @param num_dump_threads Number of AICPU scheduling threads
 * @return Total bytes for DumpDataHeader + DumpBufferState array
 */
inline size_t calc_dump_data_size(int num_dump_threads) {
    return sizeof(DumpDataHeader) + num_dump_threads * sizeof(DumpBufferState);
}

/**
 * Calculate per-thread arena size from configuration constants.
 *
 * @return Arena size in bytes per thread
 */
inline uint64_t calc_dump_arena_size() {
    return static_cast<uint64_t>(PLATFORM_DUMP_BUFFERS_PER_THREAD) * PLATFORM_DUMP_RECORDS_PER_BUFFER *
           PLATFORM_DUMP_AVG_TENSOR_BYTES;
}

/**
 * Get DumpDataHeader pointer.
 *
 * @param base_ptr Dump shared memory base address
 * @return DumpDataHeader pointer
 */
inline DumpDataHeader *get_dump_header(void *base_ptr) { return reinterpret_cast<DumpDataHeader *>(base_ptr); }

/**
 * Get DumpBufferState array start address (after DumpDataHeader).
 *
 * @param base_ptr Dump shared memory base address
 * @return DumpBufferState array pointer
 */
inline DumpBufferState *get_dump_buffer_states(void *base_ptr) {
    return reinterpret_cast<DumpBufferState *>(reinterpret_cast<char *>(base_ptr) + sizeof(DumpDataHeader));
}

/**
 * Get DumpBufferState for specified thread.
 *
 * @param base_ptr Dump shared memory base address
 * @param thread_idx Thread index (0 ~ num_dump_threads-1)
 * @return DumpBufferState pointer
 */
inline DumpBufferState *get_dump_buffer_state(void *base_ptr, int thread_idx) {
    return &get_dump_buffer_states(base_ptr)[thread_idx];
}

#ifdef __cplusplus
}
#endif
