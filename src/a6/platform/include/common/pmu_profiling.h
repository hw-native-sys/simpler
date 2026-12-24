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
 * @brief AICore PMU configuration. Event IDs still require A6 validation.
 *
 * PMU event ID tables (values from pypto's aicore_prof.h DAV_3510 config,
 * CANN Open Software License 2.0). Register offsets live in platform_config.h
 * and are accessed via RegId / reg_index().
 *
 * Streaming buffer design (mirrors a2a3 pmu_profiling.h):
 *   PmuFreeQueue       — SPSC queue: Host pushes free PmuBuffers, AICPU pops them.
 *   PmuBufferState     — Per-core state: current active buffer pointer + free_queue.
 *   PmuDataHeader      — Fixed shared-memory header: per-thread ready queues.
 *   PmuBuffer          — Fixed-capacity record buffer (PLATFORM_PMU_RECORDS_PER_BUFFER).
 *
 * Host shadows are transferred via rtMemcpy.
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <cstddef>

#include "common/core_type.h"
#include "common/platform_config.h"
// The owning runtime's task handle. Each runtime has its own TaskId in its own
// namespace, and the include path resolves this bare name to whichever runtime is
// being built: src/common/<runtime> is on that build's include path, and reaching
// both headers from one scope is a compile error rather than a silent pick.
#include "task_id.h"

/**
 * PMU event type selector. Values match pypto's PROF_PMU_EVENT_TYPE (see
 * pmu_common.cpp::SetPmuEventTypeDAV3510 for the per-counter event IDs
 * used on DAV_3510).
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
 * Initialization records Enabled, Disabled or NoWindow. When a window is
 * available, the close sample independently reports Held or Lost based
 * on both enable bits just before register restoration. Only an Enabled
 * init paired with a Lost close shows that an enable was cleared during
 * the run. Neither sample establishes that the per-task gate opened.
 *
 * Each readback encodes the physical core ID in bits [7:0] and the low
 * six bits of PMU_CTRL_0 and PMU_CTRL_1 in [13:8] and [19:14].
 */
constexpr uint32_t PMU_NOTE_PHYSICAL_BITS = 8;
constexpr uint32_t PMU_NOTE_PHYSICAL_MASK = (1U << PMU_NOTE_PHYSICAL_BITS) - 1;
static_assert(PLATFORM_PHYSICAL_CORE_IDS <= PMU_NOTE_PHYSICAL_MASK + 1);
enum class PmuNote : uint32_t {
    None = 0,      // no observation (PMU off, or no terminal bank mapped)
    NoWindow = 1,  // this core has no PMU register window to program
    Enabled = 2,   // init read-back carries the enable this run wrote
    Disabled = 3,  // init read-back does not; the payload is the observed word
    Held = 4,      // both enables set at close
    Lost = 5,      // at least one enable missing at close
};

constexpr uint32_t pmu_note_code(PmuNote note) { return static_cast<uint32_t>(note); }

/**
 * Event ID table for a single event type.
 * event_ids[i] programs PMU_CNTi_IDX; counters[i] in the PmuRecord is the
 * value of PMU_CNTi after the task completes.
 * counter_names[i] is the human-readable CSV column name for counter i.
 * Empty string ("") marks an unused slot.
 *
 * Names match pypto's tilefwk_pmu_to_csv.py table_pmu_header_3510 tables.
 * Each event table reserves ten counter slots. Unused slots are "" / 0.
 */
struct PmuEventConfig {
    uint32_t event_ids[PMU_COUNTER_COUNT];
    const char *counter_names[PMU_COUNTER_COUNT];
};
static_assert(std::is_trivially_copyable_v<PmuEventConfig> && std::is_standard_layout_v<PmuEventConfig>);

// DAV_3510 event tables. Event IDs come from pypto's
// pmu_common.cpp::SetPmuEventTypeDAV3510; counter names come from pypto's
// tilefwk_pmu_to_csv.py table_pmu_header_3510. Empty string "" marks an
// unused counter slot.
constexpr PmuEventConfig PMU_EVENTS_ARITHMETIC = {
    {0x323, 0x324, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0},
    {"cube_fp_instr_busy", "cube_int_instr_busy", "", "", "", "", "", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_PIPE_UTIL = {
    {0x501, 0x301, 0x1, 0x701, 0x202, 0x203, 0x34, 0x35, 0x714, 0x0},
    {"pmu_idc_aic_vec_busy_o", "cube_instr_busy", "scalar_instr_busy", "mte1_instr_busy", "mte2_instr_busy",
     "mte3_instr_busy", "icache_req", "icache_miss", "pmu_fix_instr_busy", ""},
};
constexpr PmuEventConfig PMU_EVENTS_MEMORY = {
    {0x0, 0x0, 0x400, 0x401, 0x56f, 0x571, 0x570, 0x572, 0x707, 0x709},
    {"", "", "bif_sc_pmu_read_main_instr_core", "bif_sc_pmu_write_main_instr_core", "pmu_aiv_ext_rd_ub_instr",
     "ub_pmu_vec_rd_ub_acc", "pmu_aiv_ext_wr_ub_instr", "ub_pmu_vec_wr_ub_acc", "pmu_rd_l1_instr", "pmu_wr_l1_instr"},
};
constexpr PmuEventConfig PMU_EVENTS_MEMORY_L0 = {
    {0x304, 0x703, 0x306, 0x705, 0x712, 0x30a, 0x308, 0x0, 0x0, 0x0},
    {"cube_sc_pmu_read_l0a_instr", "pmu_wr_l0a_instr", "cube_sc_pmu_read_l0b_instr", "pmu_wr_l0b_instr",
     "fixp_rd_l0c_instr", "cube_sc_pmu_read_l0c_instr", "cube_sc_pmu_write_l0c_instr", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_RESOURCE_CONFLICT = {
    {0x3556, 0x3540, 0x3502, 0x3528, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0},
    {"stu_pmu_wctl_ub_cflt", "ldu_pmu_ib_ub_cflt", "pmu_idc_aic_vec_instr_vf_busy_o", "idu_pmu_ins_iss_cnt", "", "", "",
     "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_MEMORY_UB = {
    {0x3, 0x5, 0x70c, 0x206, 0x204, 0x571, 0x572, 0x0, 0x0, 0x0},
    {"pmu_rd_acc_ub_instr_p", "pmu_wr_acc_ub_instr_p", "pmu_fix_wr_ub_instr", "mte_sc_pmu_write_acc_ub_instr_0",
     "mte_sc_pmu_read_acc_ub_instr_0", "ub_pmu_vec_rd_ub_acc", "ub_pmu_vec_wr_ub_acc", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_L2_CACHE = {
    {0x424, 0x425, 0x426, 0x42a, 0x42b, 0x42c, 0x0, 0x0, 0x0, 0x0},
    {"bif_sc_pmu_ar_close_l2_hit_core", "bif_sc_pmu_ar_close_l2_miss_core", "bif_sc_pmu_ar_close_l2_victim_core",
     "bif_sc_pmu_aw_close_l2_hit_core", "bif_sc_pmu_aw_close_l2_miss_core", "bif_sc_pmu_aw_close_l2_victim_core", "",
     "", "", ""},
};

/**
 * Resolve an event type to the DAV_3510 event table. Returns nullptr for
 * unknown values (caller falls back to PIPE_UTILIZATION).
 */
inline const PmuEventConfig *pmu_resolve_event_config(PmuEventType event_type) {
    switch (event_type) {
    case PmuEventType::ARITHMETIC_UTILIZATION:
        return &PMU_EVENTS_ARITHMETIC;
    case PmuEventType::PIPE_UTILIZATION:
        return &PMU_EVENTS_PIPE_UTIL;
    case PmuEventType::MEMORY:
        return &PMU_EVENTS_MEMORY;
    case PmuEventType::MEMORY_L0:
        return &PMU_EVENTS_MEMORY_L0;
    case PmuEventType::RESOURCE_CONFLICT:
        return &PMU_EVENTS_RESOURCE_CONFLICT;
    case PmuEventType::MEMORY_UB:
        return &PMU_EVENTS_MEMORY_UB;
    case PmuEventType::L2_CACHE:
        return &PMU_EVENTS_L2_CACHE;
    }
    return nullptr;
}

// =============================================================================
// PMU Record
// =============================================================================

/**
 * AICPU adds task identity and kernel metadata to the counters supplied
 * by an IPC4 ring slot or a staged Calendar subtask.
 */
struct PmuRecord {
    TaskId task_id;                            // Identity, in the minting runtime's layout
    uint32_t func_id;                          // Kernel function identifier (AICPU-owned)
    CoreType core_type;                        // AIC or AIV (AICPU-owned)
    uint64_t pmu_total_cycles;                 // PMU_CNT_TOTAL (64-bit combined)
    uint32_t pmu_counters[PMU_COUNTER_COUNT];  // PMU_CNT0..CNT9
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuRecord> && std::is_standard_layout_v<PmuRecord>);

// =============================================================================
// PmuAicoreRing - Stable AICore→AICPU Staging Ring (per core, never rotated)
// =============================================================================

/**
 * One task's counters as AICore staged them, before AICPU attaches an identity.
 *
 * `reg_task_id` is the per-core dispatch token AICore read from its register,
 * not a task id: it says which dispatch these counters belong to, and AICPU
 * matches it against the token it is completing. AICore publishes it last, so
 * a non-matching slot is one AICore has not filled yet. Nothing here is a task
 * identity and nothing here is AICPU-owned — both of those live in PmuRecord.
 */
struct PmuAicoreSlot {
    uint64_t pmu_total_cycles;                 // PMU_CNT_TOTAL (64-bit combined)
    uint32_t pmu_counters[PMU_COUNTER_COUNT];  // PMU_CNT0..CNT9
    uint32_t reg_task_id;                      // Per-core dispatch token; published last
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuAicoreSlot> && std::is_standard_layout_v<PmuAicoreSlot>);

// One slot per cache line, which is what lets AICore commit a staged snapshot
// with a single dcci and AICPU read the token and the counters together.
static_assert(sizeof(PmuAicoreSlot) == 64, "PmuAicoreSlot must stay one cache line");

/**
 * Per-core PMU staging ring for IPC4 dispatch, written exclusively by AICore.
 *
 * AICore reads PMU MMIO itself (via ld_dev) and stores each task's snapshot
 * in `dual_issue_slots[reg_task_id % PLATFORM_PMU_AICORE_RING_SIZE]`.
 * The ring is allocated once by the host and addressed through
 * `PmuBufferState[block_idx].aicore_ring_ptr` (also published into the
 * `KernelArgs::aicore_pmu_ring_addrs` the AICore kernel entry forwards
 * into `set_aicore_pmu_ring()`); its address is never reassigned, so AICore
 * writes are decoupled from AICPU's PmuBuffer rotation.
 */
struct PmuAicoreRing {
    PmuAicoreSlot dual_issue_slots[PLATFORM_PMU_AICORE_RING_SIZE];
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuAicoreRing> && std::is_standard_layout_v<PmuAicoreRing>);

// =============================================================================
// PMU Streaming Buffer Structures (mirrors a2a3 pmu_profiling.h)
// =============================================================================

/**
 * The host supplies fixed-capacity buffers via the per-core free queue.
 * AICPU alone writes and rotates these buffers for both staging paths.
 */
struct PmuBuffer {
    PmuRecord records[PLATFORM_PMU_RECORDS_PER_BUFFER];
    volatile uint32_t count;
    uint32_t pad_align;  // Aligns recording_key to 8 B

    // AICPU stamps both identifiers on acquisition. The key selects
    // the recording and the sequence selects one execution within it.
    // The host consumes both before returning the buffer to the pool.
    volatile uint64_t recording_key;
    volatile uint32_t local_seq;  // Buffer's position within its own run
    uint64_t execution_sequence;
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuBuffer> && std::is_standard_layout_v<PmuBuffer>);

// Identity lives in the alignment tail `count` already had, so the buffer does
// not grow — it is 32 KB per core.
static_assert(
    sizeof(PmuBuffer) == sizeof(PmuRecord) * PLATFORM_PMU_RECORDS_PER_BUFFER + 64,
    "DFX identity grew PmuBuffer past its former alignment tail"
);
static_assert(offsetof(PmuBuffer, records) == 0, "PmuBuffer::records must stay first");

/**
 * SPSC lock-free queue for free PmuBuffer management.
 *
 * Producer: Host (PmuCollector thread) pushes recycled/new buffers.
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
static_assert(std::is_trivially_copyable_v<PmuFreeQueue> && std::is_standard_layout_v<PmuFreeQueue>);

static_assert(sizeof(PmuFreeQueue) == 128, "PmuFreeQueue must be 128 bytes");

/**
 * Per-core PMU buffer state.
 *
 * Writers:
 *   free_queue.tail:           Host writes (pushes new/recycled buffers)
 *   free_queue.head:           Device writes (pops buffers)
 *   current_buf_ptr:           Device writes (after pop), Host reads (for collect/drain)
 *   aicore_ring_ptr:           Host writes once at init, AICPU reads
 *   current_buf_seq:           Device writes (monotonic counter)
 *   total_record_count:        Device writes — monotonic count of every task the
 *                              AICPU attempted to record (collected + dropped + mismatch)
 *   dropped_record_count:      Device writes (tasks whose PmuRecord was never handed
 *                              to the host: free_queue empty, ready_queue full,
 *                              no active buffer)
 *   mismatch_record_count:     Device writes — slots where AICore had not yet
 *                              published the expected reg_task_id (hard invariant
 *                              violation, distinct from capacity drops)
 *
 * Host reads dropped / mismatch / total at finalize time to cross-check:
 *   collected_on_host + sum(dropped) + sum(mismatch) == sum(total)
 */
struct PmuBufferState {
    PmuFreeQueue free_queue;                   // SPSC queue of free PmuBuffer addresses
    volatile uint64_t current_buf_ptr;         // Current active PmuBuffer (0 = none)
    volatile uint64_t aicore_ring_ptr;         // Stable AICore staging ring (PmuAicoreRing*)
    volatile uint32_t current_buf_seq;         // Sequence number for ordering
    volatile uint32_t total_record_count;      // Total tasks the AICPU attempted to record
    volatile uint32_t dropped_record_count;    // Tasks whose record was dropped on device
    volatile uint32_t mismatch_record_count;   // Tasks lost to ring/task_id invariant violation
    volatile uint32_t published_record_count;  // Records inside buffers committed to the ready queue
    volatile uint32_t published_buffer_count;  // Successful ready-queue commits
    uint32_t pad[6];                           // Pad to 192 bytes
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuBufferState> && std::is_standard_layout_v<PmuBufferState>);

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
static_assert(std::is_trivially_copyable_v<PmuReadyQueueEntry> && std::is_standard_layout_v<PmuReadyQueueEntry>);

static_assert(PLATFORM_MAX_CORES <= UINT16_MAX && PLATFORM_PMU_RECORDS_PER_BUFFER <= UINT16_MAX);
static_assert(sizeof(PmuReadyQueueEntry) == 32, "PmuReadyQueueEntry must be 32 bytes");

/**
 * PMU data fixed header, located at the start of PMU shared memory.
 *
 * Per-thread ready queues (one per AICPU scheduling thread):
 *   Producer: AICPU thread (adds full PmuBuffers)
 *   Consumer: Host PmuCollector thread
 */
struct PmuDataHeader {
    PmuReadyQueueEntry queues[PLATFORM_MAX_AICPU_THREADS][PLATFORM_PMU_READYQUEUE_SIZE];
    volatile uint32_t queue_heads[PLATFORM_MAX_AICPU_THREADS];  // Host reads (consumer)
    volatile uint32_t queue_tails[PLATFORM_MAX_AICPU_THREADS];  // AICPU writes (producer)
    uint32_t num_cores;
    uint32_t event_type;  // Initial pool metadata; per-run selection is in the Runtime descriptor.
    uint32_t pad[2];
} __attribute__((aligned(64)));
static_assert(std::is_trivially_copyable_v<PmuDataHeader> && std::is_standard_layout_v<PmuDataHeader>);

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
