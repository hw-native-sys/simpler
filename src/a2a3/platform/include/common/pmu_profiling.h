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
 * @file pmu_profiling.h
 * @brief DAV_2201 (a2a3) AICore Performance Monitoring Unit configuration
 *
 * PMU event ID tables (values from pypto's `pmu_common.cpp`, CANN Open
 * Software License 2.0). Register offsets live in platform_config.h and are
 * accessed via RegId / reg_index().
 *
 * Streaming buffer design (mirrors chip_swimlane_profiling.h):
 *   PmuFreeQueue    — SPSC queue: Host pushes free PmuBuffers, AICPU pops them.
 *   PmuBufferState  — Per-core state: current active buffer pointer + free_queue.
 *   PmuDataHeader   — Fixed shared-memory header: per-thread ready queues.
 *   PmuBuffer       — Fixed-capacity record buffer (PLATFORM_PMU_RECORDS_PER_BUFFER).
 */

#ifndef SRC_A2A3_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_
#define SRC_A2A3_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_

#include <cstdint>
#include <cstddef>

#include "common/core_type.h"
#include "common/platform_config.h"
// The owning runtime's task handle. Each runtime has its own TaskId in its own
// namespace, and the include path resolves this bare name to whichever runtime is
// being built: src/common/<runtime> is on that build's include path, and reaching
// both headers from one scope is a compile error rather than a silent pick.
#include "task_id.h"

// DAV_2201 hardware counter count.
constexpr int PMU_COUNTER_COUNT_A2A3 = 8;

/**
 * What this core's control register read back right after its counting window
 * was programmed, as the one `DiagnosticRunTerminal::producer_note` this
 * producer writes for the run that claimed its entry.
 *
 * It answers one question and no others: did the enable this run wrote survive
 * to be read back on this core. It is **not** evidence about the AICore `CTRL`
 * gate — that bit is an AICore SPR with no AICPU read path — nor that any cycle
 * was counted, nor about which window a core's physical id resolved to. A run
 * whose rows read zero with every core reporting `ENABLED` has only had one
 * candidate removed.
 *
 * `NO_WINDOW` keeps a core the platform gave no register address — sim, or a
 * misconfigured table — distinguishable from a core that was programmed and
 * read back zero, which `DISABLED` reports with the observed word in the note's
 * payload.
 *
 * The payload also carries the **physical core id this logical core reported**,
 * because that id is what selected the register window and no artifact
 * otherwise records it: a PMU row names the logical core, while the address it
 * was measured through came from `pmu_reg_addrs[physical_core_id]`. With the
 * base and strides the host states once per table build, those two together are
 * the address the run actually used, which is what separates a window that was
 * programmed and lost its enable from one that was never this core's.
 *
 * **Two instants, not one.** `ENABLED` / `DISABLED` are what the window held
 * when this run programmed it, before a single task ran — an init-time fact,
 * and the only one a run that never reached its close leaves. `HELD` / `LOST`
 * replace it at that core's close, after every task of the run has executed,
 * and are the task-time fact: `HELD` says the enable this run wrote was still
 * there when the run ended, `LOST` says it was not. A note still reading
 * `ENABLED` therefore means the close never observed this core, which is itself
 * the finding. Neither says whether the AICore opened its own per-task gate, so
 * neither is evidence that a counter was counting; what they separate is "the
 * window was never armed" from "it was armed and something cleared it" from
 * "it was armed and stayed armed, so the measurement is the suspect".
 *
 * Payload layout, 24 bits: physical core id in [6:0], the observed `PMU_CTRL_0`
 * in [23:7] — the word read at whichever instant the code names.
 */
#define PMU_NOTE_PHYSICAL_BITS 7
#define PMU_NOTE_PHYSICAL_MASK 0x7Fu
enum : uint32_t {
    PMU_NOTE_NONE = 0,       // no observation (PMU off, or no terminal bank mapped)
    PMU_NOTE_NO_WINDOW = 1,  // this core has no PMU register window to program
    PMU_NOTE_ENABLED = 2,    // init read-back carries the enable this run wrote
    PMU_NOTE_DISABLED = 3,   // init read-back does not; the payload is the observed word
    PMU_NOTE_HELD = 4,       // enabled at init and still enabled at this core's close
    PMU_NOTE_LOST = 5,       // enabled at init, not enabled at close; payload is the close word
};

/**
 * PMU event type selector. Values match pypto's `PROF_PMU_EVENT_TYPE`.
 * Simpler exposes this through the SIMPLER_PMU_EVENT_TYPE environment variable.
 */
enum class PmuEventType : uint32_t {
    ARITHMETIC_UTILIZATION = 1,
    PIPE_UTILIZATION = 2,  // default
    MEMORY = 4,
    MEMORY_L0 = 5,
    RESOURCE_CONFLICT = 6,
    MEMORY_UB = 7,
    L2_CACHE = 8,
};

constexpr uint32_t PMU_EVENT_TYPE_DEFAULT = static_cast<uint32_t>(PmuEventType::PIPE_UTILIZATION);

/**
 * Event ID table for a single event type.
 * `event_ids[i]` programs PMU_CNTi_IDX; `pmu_counters[i]` in the PmuRecord is the
 * value of PMU_CNTi after the task completes.
 * `counter_names[i]` is the human-readable CSV column name for counter i.
 * Empty string ("") marks an unused slot.
 *
 * Names match pypto's `tilefwk_pmu_to_csv.py` so CSVs are comparable across projects.
 */
struct PmuEventConfig {
    uint32_t event_ids[PMU_COUNTER_COUNT_A2A3];
    const char *counter_names[PMU_COUNTER_COUNT_A2A3];
};

// DAV_2201 event tables (values from pypto pmu_common.cpp SetPmuEventTypeDAV2201).
// Counter names follow pypto's tilefwk_pmu_to_csv.py tables for cross-project consistency.
constexpr PmuEventConfig PMU_EVENTS_A2A3_ARITHMETIC = {
    {0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f, 0x0},
    {"cube_fp16_exec", "cube_int8_exec", "vec_fp32_exec", "vec_fp16_128lane_exec", "vec_fp16_64lane_exec",
     "vec_int32_exec", "vec_misc_exec", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_PIPE_UTIL = {
    {0x08, 0x0a, 0x09, 0x0b, 0x0c, 0x0d, 0x55, 0x54},
    {"vec_busy_cycles", "cube_busy_cycles", "scalar_busy_cycles", "mte1_busy_cycles", "mte2_busy_cycles",
     "mte3_busy_cycles", "icache_miss", "icache_req"},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_MEMORY = {
    {0x15, 0x16, 0x31, 0x32, 0x0f, 0x10, 0x12, 0x13},
    {"ub_read_req", "ub_write_req", "l1_read_req", "l1_write_req", "l2_read_req", "l2_write_req", "main_read_req",
     "main_write_req"},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_MEMORY_L0 = {
    {0x1b, 0x1c, 0x21, 0x22, 0x27, 0x28, 0x0, 0x0},
    {"l0a_read_req", "l0a_write_req", "l0b_read_req", "l0b_write_req", "l0c_read_req", "l0c_write_req", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_RESOURCE_CONFLICT = {
    {0x64, 0x65, 0x66, 0x0, 0x0, 0x0, 0x0, 0x0},
    {"bankgroup_stall_cycles", "bank_stall_cycles", "vec_resc_conflict_cycles", "", "", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_MEMORY_UB = {
    {0x3d, 0x10, 0x13, 0x3e, 0x43, 0x44, 0x37, 0x38},
    {"ub_read_bw_mte", "l2_write_bw", "main_mem_write_bw", "ub_write_bw_mte", "ub_read_bw_vector", "ub_write_bw_vector",
     "ub_read_bw_scalar", "ub_write_bw_scalar"},
};
constexpr PmuEventConfig PMU_EVENTS_A2A3_L2_CACHE = {
    {0x500, 0x502, 0x504, 0x506, 0x508, 0x50a, 0x0, 0x0},
    {"write_cache_hit", "write_cache_miss_allocate", "r0_read_cache_hit", "r0_read_cache_miss_allocate",
     "r1_read_cache_hit", "r1_read_cache_miss_allocate", "", ""},
};

/**
 * Resolve an event type to the DAV_2201 event table. Returns nullptr for
 * unknown values (caller falls back to PIPE_UTILIZATION).
 */
inline const PmuEventConfig *pmu_resolve_event_config_a2a3(PmuEventType event_type) {
    switch (event_type) {
    case PmuEventType::ARITHMETIC_UTILIZATION:
        return &PMU_EVENTS_A2A3_ARITHMETIC;
    case PmuEventType::PIPE_UTILIZATION:
        return &PMU_EVENTS_A2A3_PIPE_UTIL;
    case PmuEventType::MEMORY:
        return &PMU_EVENTS_A2A3_MEMORY;
    case PmuEventType::MEMORY_L0:
        return &PMU_EVENTS_A2A3_MEMORY_L0;
    case PmuEventType::RESOURCE_CONFLICT:
        return &PMU_EVENTS_A2A3_RESOURCE_CONFLICT;
    case PmuEventType::MEMORY_UB:
        return &PMU_EVENTS_A2A3_MEMORY_UB;
    case PmuEventType::L2_CACHE:
        return &PMU_EVENTS_A2A3_L2_CACHE;
    }
    return nullptr;
}

// =============================================================================
// PMU Record
// =============================================================================

/**
 * Per-task PMU snapshot written by AICPU after each AICore task FIN.
 */
struct PmuRecord {
    TaskId task_id;                                 // Identity, in the minting runtime's layout
    uint32_t func_id;                               // Kernel function identifier
    CoreType core_type;                             // AIC or AIV
    uint64_t pmu_total_cycles;                      // PMU_CNT_TOTAL (64-bit combined)
    uint32_t pmu_counters[PMU_COUNTER_COUNT_A2A3];  // PMU_CNT0..CNT7
} __attribute__((aligned(64)));

// =============================================================================
// PMU Streaming Buffer Structures (mirrors chip_swimlane_profiling.h)
// =============================================================================

/**
 * Fixed-capacity PMU record buffer.
 * Allocated by Host, pushed into per-core free_queue.
 */
struct PmuBuffer {
    PmuRecord records[PLATFORM_PMU_RECORDS_PER_BUFFER];
    volatile uint32_t count;
    uint32_t pad_align;  // Aligns run_epoch to 8 B

    // Which run produced these records. AICPU stamps it when it acquires the
    // buffer, so it is fixed before the first record lands; the AICPU thread
    // that acquired the buffer is its only reader until the ready queue
    // publishes it, so no barrier is needed between the stamp and the
    // acquisition. It has to be consumed with the records: the pool reuses this
    // storage and a later run re-stamps it in place, so nothing may read it back
    // after the buffer is recycled.
    volatile uint64_t run_epoch;  // 0 when the producer had no run identity
    volatile uint32_t local_seq;  // Buffer's position within its own run
    uint64_t execution_sequence;
} __attribute__((aligned(64)));

// Identity lives in the alignment tail `count` already had, so the buffer does
// not grow — it is 32 KB per core.
static_assert(
    sizeof(PmuBuffer) == sizeof(PmuRecord) * PLATFORM_PMU_RECORDS_PER_BUFFER + 64,
    "run identity grew PmuBuffer past its former alignment tail"
);
static_assert(offsetof(PmuBuffer, records) == 0, "PmuBuffer::records must stay first");

/**
 * SPSC lock-free queue for free PmuBuffer management.
 *
 * Producer: Host (PmuMemoryManager thread) pushes recycled/new buffers.
 * Consumer: Device (AICPU thread) pops buffers when switching.
 *
 * Memory ordering:
 *   Device pop:  rmb() → read tail → read buffer_ptrs[head % COUNT] → rmb() → write head → wmb()
 *   Host push:   write buffer_ptrs[tail % COUNT] → wmb() → write tail → wmb()
 */
struct PmuFreeQueue {
    volatile uint64_t buffer_ptrs[PLATFORM_PMU_SLOT_COUNT];  // 4 * 8 = 32 bytes
    volatile uint32_t head;                                  // Consumer read position (Device increments)
    volatile uint32_t tail;                                  // Producer write position (Host increments)
    uint32_t pad[22];                                        // Pad 40 + 88 -> 128 bytes
} __attribute__((aligned(64)));

static_assert(sizeof(PmuFreeQueue) == 128, "PmuFreeQueue must be 128 bytes");

/**
 * Per-core PMU buffer state.
 *
 * Writers:
 *   free_queue.tail:        Host writes (pushes new/recycled buffers)
 *   free_queue.head:        Device writes (pops buffers)
 *   current_buf_ptr:        Device writes (after pop), Host reads (for collect/drain)
 *   current_buf_seq:        Device writes (monotonic counter)
 *   dropped_record_count:   Device writes (tasks whose PmuRecord was never handed
 *                           to the host, e.g. free_queue empty, ready_queue full,
 *                           no active buffer)
 *   total_record_count:     Device writes — monotonic count of every task the
 *                           AICPU attempted to record (success + dropped)
 *
 * Host reads dropped / total at finalize time to cross-check:
 *   collected_on_host + sum(dropped) == sum(total)
 */
struct PmuBufferState {
    PmuFreeQueue free_queue;                   // SPSC queue of free PmuBuffer addresses
    volatile uint64_t current_buf_ptr;         // Current active PmuBuffer (0 = none)
    volatile uint32_t current_buf_seq;         // Sequence number for ordering
    volatile uint32_t dropped_record_count;    // Tasks whose record was dropped on device
    volatile uint32_t total_record_count;      // Total tasks the AICPU attempted to record
    volatile uint32_t published_record_count;  // Records inside buffers committed to the ready queue
    volatile uint32_t published_buffer_count;  // Successful ready-queue commits
    uint32_t pad[9];                           // Pad to 192 bytes
} __attribute__((aligned(64)));

static_assert(sizeof(PmuBufferState) == 192, "PmuBufferState must be 192 bytes");

/**
 * Ready queue entry.
 * When a PmuBuffer is full, AICPU adds this entry to the thread's ready queue.
 */
struct PmuReadyQueueEntry {
    uint16_t core_index;
    uint16_t record_count;
    uint32_t buffer_seq;
    uint64_t buffer_ptr;
    uint64_t recording_key;
    uint64_t execution_sequence;
} __attribute__((aligned(32)));

static_assert(PLATFORM_MAX_CORES <= UINT16_MAX && PLATFORM_PMU_RECORDS_PER_BUFFER <= UINT16_MAX);
static_assert(sizeof(PmuReadyQueueEntry) == 32, "PmuReadyQueueEntry must be 32 bytes");

/**
 * PMU data fixed header, located at the start of PMU shared memory.
 *
 * Per-thread ready queues (one per AICPU scheduling thread):
 *   Producer: AICPU thread (adds full PmuBuffers)
 *   Consumer: Host PmuMemoryManager thread
 */
struct PmuDataHeader {
    PmuReadyQueueEntry queues[PLATFORM_MAX_AICPU_THREADS][PLATFORM_PMU_READYQUEUE_SIZE];
    volatile uint32_t queue_heads[PLATFORM_MAX_AICPU_THREADS];  // Host reads (consumer)
    volatile uint32_t queue_tails[PLATFORM_MAX_AICPU_THREADS];  // AICPU writes (producer)
    uint32_t num_cores;
    uint32_t event_type;  // Initial pool metadata; per-run selection is in the Runtime descriptor.
} __attribute__((aligned(64)));

// =============================================================================
// Helper Functions
// =============================================================================

inline size_t calc_pmu_data_size(int num_cores) {
    return sizeof(PmuDataHeader) + static_cast<size_t>(num_cores) * sizeof(PmuBufferState);
}

inline PmuDataHeader *get_pmu_header(void *base_ptr) { return reinterpret_cast<PmuDataHeader *>(base_ptr); }

inline PmuBufferState *get_pmu_buffer_state(void *base_ptr, int core_id) {
    return reinterpret_cast<PmuBufferState *>(reinterpret_cast<char *>(base_ptr) + sizeof(PmuDataHeader)) + core_id;
}

#endif  // SRC_A2A3_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_
