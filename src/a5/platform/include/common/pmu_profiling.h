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
 * @brief DAV_3510 (a5) AICore Performance Monitoring Unit configuration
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
 * a5 has no halHostRegister (DAV_3510), so host↔device SPSC fields are
 * read/written via rtMemcpy (onboard) or memcpy (sim), using host shadow
 * buffers — same pattern as a5 chip_swimlane_collector and args_dump_collector.
 */

#ifndef SRC_A5_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_
#define SRC_A5_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_

#include <cstdint>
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
 * read back zero, which `DISABLED` reports with the observed words in the
 * note's payload.
 *
 * The payload also carries the **physical core id this logical core reported**,
 * because that id is what selected the register window and no artifact
 * otherwise records it: a PMU row names the logical core, while the address it
 * was measured through came from `regs[physical_core_id]` — which on this
 * architecture is the same table the handshake uses. With the extent the host
 * states once per table build, those two are the address the run actually used.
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
 * Payload layout, 19 of 24 bits: physical core id in [6:0], the observed
 * `PMU_CTRL_0` low bits in [12:7], the observed `PMU_CTRL_1` low bits in
 * [18:13] — the words read at whichever instant the code names.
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
 * Event ID table for a single event type.
 * event_ids[i] programs PMU_CNTi_IDX; counters[i] in the PmuRecord is the
 * value of PMU_CNTi after the task completes.
 * counter_names[i] is the human-readable CSV column name for counter i.
 * Empty string ("") marks an unused slot.
 *
 * Names match pypto's tilefwk_pmu_to_csv.py table_pmu_header_3510 tables.
 * a5 has 10 counter slots; unused slots are "" / 0.
 */
struct PmuEventConfig {
    uint32_t event_ids[PMU_COUNTER_COUNT_A5];
    const char *counter_names[PMU_COUNTER_COUNT_A5];
};

// DAV_3510 event tables. Event IDs come from pypto's
// pmu_common.cpp::SetPmuEventTypeDAV3510; counter names come from pypto's
// tilefwk_pmu_to_csv.py table_pmu_header_3510. Empty string "" marks an
// unused counter slot.
constexpr PmuEventConfig PMU_EVENTS_A5_ARITHMETIC = {
    {0x323, 0x324, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0},
    {"cube_fp_instr_busy", "cube_int_instr_busy", "", "", "", "", "", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A5_PIPE_UTIL = {
    {0x501, 0x301, 0x1, 0x701, 0x202, 0x203, 0x34, 0x35, 0x714, 0x0},
    {"pmu_idc_aic_vec_busy_o", "cube_instr_busy", "scalar_instr_busy", "mte1_instr_busy", "mte2_instr_busy",
     "mte3_instr_busy", "icache_req", "icache_miss", "pmu_fix_instr_busy", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A5_MEMORY = {
    {0x0, 0x0, 0x400, 0x401, 0x56f, 0x571, 0x570, 0x572, 0x707, 0x709},
    {"", "", "bif_sc_pmu_read_main_instr_core", "bif_sc_pmu_write_main_instr_core", "pmu_aiv_ext_rd_ub_instr",
     "ub_pmu_vec_rd_ub_acc", "pmu_aiv_ext_wr_ub_instr", "ub_pmu_vec_wr_ub_acc", "pmu_rd_l1_instr", "pmu_wr_l1_instr"},
};
constexpr PmuEventConfig PMU_EVENTS_A5_MEMORY_L0 = {
    {0x304, 0x703, 0x306, 0x705, 0x712, 0x30a, 0x308, 0x0, 0x0, 0x0},
    {"cube_sc_pmu_read_l0a_instr", "pmu_wr_l0a_instr", "cube_sc_pmu_read_l0b_instr", "pmu_wr_l0b_instr",
     "fixp_rd_l0c_instr", "cube_sc_pmu_read_l0c_instr", "cube_sc_pmu_write_l0c_instr", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A5_RESOURCE_CONFLICT = {
    {0x3556, 0x3540, 0x3502, 0x3528, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0},
    {"stu_pmu_wctl_ub_cflt", "ldu_pmu_ib_ub_cflt", "pmu_idc_aic_vec_instr_vf_busy_o", "idu_pmu_ins_iss_cnt", "", "", "",
     "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A5_MEMORY_UB = {
    {0x3, 0x5, 0x70c, 0x206, 0x204, 0x571, 0x572, 0x0, 0x0, 0x0},
    {"pmu_rd_acc_ub_instr_p", "pmu_wr_acc_ub_instr_p", "pmu_fix_wr_ub_instr", "mte_sc_pmu_write_acc_ub_instr_0",
     "mte_sc_pmu_read_acc_ub_instr_0", "ub_pmu_vec_rd_ub_acc", "ub_pmu_vec_wr_ub_acc", "", "", ""},
};
constexpr PmuEventConfig PMU_EVENTS_A5_L2_CACHE = {
    {0x424, 0x425, 0x426, 0x42a, 0x42b, 0x42c, 0x0, 0x0, 0x0, 0x0},
    {"bif_sc_pmu_ar_close_l2_hit_core", "bif_sc_pmu_ar_close_l2_miss_core", "bif_sc_pmu_ar_close_l2_victim_core",
     "bif_sc_pmu_aw_close_l2_hit_core", "bif_sc_pmu_aw_close_l2_miss_core", "bif_sc_pmu_aw_close_l2_victim_core", "",
     "", "", ""},
};

/**
 * Resolve an event type to the DAV_3510 event table. Returns nullptr for
 * unknown values (caller falls back to PIPE_UTILIZATION).
 */
inline const PmuEventConfig *pmu_resolve_event_config_a5(PmuEventType event_type) {
    switch (event_type) {
    case PmuEventType::ARITHMETIC_UTILIZATION:
        return &PMU_EVENTS_A5_ARITHMETIC;
    case PmuEventType::PIPE_UTILIZATION:
        return &PMU_EVENTS_A5_PIPE_UTIL;
    case PmuEventType::MEMORY:
        return &PMU_EVENTS_A5_MEMORY;
    case PmuEventType::MEMORY_L0:
        return &PMU_EVENTS_A5_MEMORY_L0;
    case PmuEventType::RESOURCE_CONFLICT:
        return &PMU_EVENTS_A5_RESOURCE_CONFLICT;
    case PmuEventType::MEMORY_UB:
        return &PMU_EVENTS_A5_MEMORY_UB;
    case PmuEventType::L2_CACHE:
        return &PMU_EVENTS_A5_L2_CACHE;
    }
    return nullptr;
}

// =============================================================================
// PMU Record
// =============================================================================

/**
 * Per-task PMU snapshot, written by AICPU into a PmuBuffer after each AICore
 * task FIN. It takes the counters from the AICore staging slot and adds the
 * identity and kernel metadata only AICPU knows.
 */
struct PmuRecord {
    TaskId task_id;                               // Identity, in the minting runtime's layout
    uint32_t func_id;                             // Kernel function identifier (AICPU-owned)
    CoreType core_type;                           // AIC or AIV (AICPU-owned)
    uint64_t pmu_total_cycles;                    // PMU_CNT_TOTAL (64-bit combined)
    uint32_t pmu_counters[PMU_COUNTER_COUNT_A5];  // PMU_CNT0..CNT9
} __attribute__((aligned(64)));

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
    uint64_t pmu_total_cycles;                    // PMU_CNT_TOTAL (64-bit combined)
    uint32_t pmu_counters[PMU_COUNTER_COUNT_A5];  // PMU_CNT0..CNT9
    uint32_t reg_task_id;                         // Per-core dispatch token; published last
} __attribute__((aligned(64)));

// One slot per cache line, which is what lets AICore commit a staged snapshot
// with a single dcci and AICPU read the token and the counters together.
static_assert(sizeof(PmuAicoreSlot) == 64, "PmuAicoreSlot must stay one cache line");

/**
 * Per-core PMU staging ring written exclusively by AICore.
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

// =============================================================================
// PMU Streaming Buffer Structures (mirrors a2a3 pmu_profiling.h)
// =============================================================================

/**
 * Fixed-capacity PMU record buffer.
 * Allocated by Host, pushed into per-core free_queue, rotated by AICPU when
 * full. Owned and written exclusively by AICPU: AICore never touches this
 * memory. AICPU reads the snapshot from PmuAicoreRing::dual_issue_slots and
 * commits into records[count++] on COND FIN.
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

#endif  // SRC_A5_PLATFORM_INCLUDE_COMMON_PMU_PROFILING_H_
