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
 * @file pmu_collector_aicpu.cpp
 * @brief AICPU-side PMU init/finalize + record commit from AICore staging-ring slot (a5)
 *
 * Buffer switching mirrors a2a3 pmu_collector_aicpu.cpp:
 *   - SPSC free_queue: Host pushes free PmuBuffers, AICPU pops when switching.
 *   - Per-thread ready_queue: AICPU enqueues full buffers for host collection.
 *   - Full buffers are published before AICPU tries to recover a replacement.
 *     If recovery is delayed, later records are counted as dropped until host
 *     replenishes free_queue.
 *
 * a5-specific: AICore reads PMU MMIO itself (via ld_dev) and writes the
 * snapshot into a per-core stable PmuAicoreRing
 * (state.aicore_ring_ptr); AICPU validates the slot and commits into
 * records[] on COND FIN. The ring address is set once by the host and
 * never reassigned, so the AICore writer is decoupled from the AICPU
 * PmuBuffer rotation.
 */

#include "aicpu/pmu_collector_aicpu.h"

#include <cstring>

#include "aicpu/platform_regs.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/diagnostic_run_terminal_aicpu.h"
#include "aicpu/profiler_device_engine.h"
#include "common/diagnostic_run_terminal.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/unified_log.h"

static uint64_t g_platform_pmu_base = 0;
static bool g_enable_pmu = false;

/**
 * Optional per-invocation producer-accounting bank, supplied by KernelArgs.
 * Zero disables terminal publication: ordinary serialized collection reads live
 * accounting, while recorded windows cannot use replay-reset counters as a
 * cumulative total. Device entry resets per-core accounting in either case.
 */
static uint64_t s_run_terminal_bank = 0;

// Saved CTRL register state per core, indexed by logical core_id.
// Populated by pmu_aicpu_init(), consumed by pmu_aicpu_finalize().
static uint32_t g_pmu_saved_ctrl0[PLATFORM_MAX_CORES];
static uint32_t g_pmu_saved_ctrl1[PLATFORM_MAX_CORES];
// What each core's control registers read back right after this run programmed
// them, held between the programming loop and the per-core loop that claims
// this run's terminal entries. Written only by the thread running
// `pmu_aicpu_init`, which is the scheduler's leader, and read only below it.
static uint32_t g_pmu_ctrl_readback_note[PLATFORM_MAX_CORES];

// Per-core cached PmuBufferState pointer and PMU header pointer.
static PmuBufferState *s_pmu_buffer_states[PLATFORM_MAX_CORES];
static PmuDataHeader *s_pmu_header = nullptr;

// Per-core cached PmuAicoreRing pointer (the stable AICore staging ring).
// Populated by pmu_aicpu_init() from state->aicore_ring_ptr (host-published
// at SHM init); read by complete_record. Never reassigned during the run.
// AICPU treats these as plain pointers (no __gm__ on AICPU).
static PmuAicoreRing *s_pmu_aicore_rings[PLATFORM_MAX_CORES];

// Per-core resolved PMU MMIO base address, keyed by logical core_id.
// Populated by pmu_aicpu_init(); 0 means "no PMU for this core" (sim).
static uint64_t s_pmu_reg_addrs[PLATFORM_MAX_CORES] = {0};

// PMU's per-run figures are compared against the host's receipts, so a counter
// that wrapped would make a lossy run look balanced. Every increment clamps at
// the sentinel the host reads as "unknown" instead.
static inline void pmu_saturating_add(volatile uint32_t &counter, uint32_t by) {
    counter = diagnostic_terminal_add_u32(counter, by);
}

static void pmu_account_lost_records(volatile uint32_t &counter, uint32_t count) {
    pmu_saturating_add(counter, count);
    simpler::dfx::device_execution::count_dropped(DfxExecutionFeature::Pmu, count);
}

static constexpr uint64_t kPmuQueueBackpressureWaitCycles = PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES;

extern "C" void set_platform_pmu_base(uint64_t pmu_data_base) { g_platform_pmu_base = pmu_data_base; }

extern "C" void set_platform_pmu_run_terminal(uint64_t bank) { s_run_terminal_bank = bank; }

extern "C" uint64_t get_platform_pmu_base() { return g_platform_pmu_base; }

extern "C" void set_pmu_enabled(bool enable) { g_enable_pmu = enable; }

extern "C" bool is_pmu_enabled() { return g_enable_pmu; }

// ---------------------------------------------------------------------------
// Low-level MMIO helpers (internal use only)
// ---------------------------------------------------------------------------

static void pmu_program_events(uint64_t reg_base, const PmuEventConfig &events) {
    for (int i = 0; i < PMU_COUNTER_COUNT_A5; i++) {
        write_reg(reg_base, reg_index(RegId::PMU_CNT0_IDX, i), events.event_ids[i]);
    }
}

static void pmu_start(uint64_t reg_base, uint32_t &saved_ctrl0, uint32_t &saved_ctrl1) {
    // Clear counters by reading them once
    for (int i = 0; i < PMU_COUNTER_COUNT_A5; i++) {
        (void)read_reg(reg_base, reg_index(RegId::PMU_CNT0, i));
    }
    (void)read_reg(reg_base, RegId::PMU_CNT_TOTAL0);
    (void)read_reg(reg_base, RegId::PMU_CNT_TOTAL1);

    // Full cycle counting range: start at 0, stop at 0xFFFFFFFF
    write_reg(reg_base, RegId::PMU_START_CYC0, 0x0);
    write_reg(reg_base, RegId::PMU_START_CYC1, 0x0);
    write_reg(reg_base, RegId::PMU_STOP_CYC0, 0xFFFFFFFF);
    write_reg(reg_base, RegId::PMU_STOP_CYC1, 0xFFFFFFFF);

    // Save and set CTRL_0 / CTRL_1 (a5 has dual control registers)
    saved_ctrl0 = static_cast<uint32_t>(read_reg(reg_base, RegId::PMU_CTRL_0));
    saved_ctrl1 = static_cast<uint32_t>(read_reg(reg_base, RegId::PMU_CTRL_1));
    write_reg(reg_base, RegId::PMU_CTRL_0, REG_MMIO_PMU_CTRL_0_ENABLE_VAL);
    write_reg(reg_base, RegId::PMU_CTRL_1, REG_MMIO_PMU_CTRL_1_ENABLE_VAL);
}

static void pmu_stop(uint64_t reg_base, uint32_t saved_ctrl0, uint32_t saved_ctrl1) {
    write_reg(reg_base, RegId::PMU_CTRL_0, saved_ctrl0);
    write_reg(reg_base, RegId::PMU_CTRL_1, saved_ctrl1);
}

// ---------------------------------------------------------------------------
// Internal: enqueue full buffer to per-thread ready_queue
// ---------------------------------------------------------------------------

struct PmuDeviceModule {
    struct Context {
        PmuDataHeader *header;
        int thread_idx;
        int core_id;
    };

    using DataHeader = PmuDataHeader;
    using State = PmuBufferState;
    using FreeQueue = PmuFreeQueue;
    using Buffer = PmuBuffer;

    static constexpr uint32_t kReadyQueueSize = PLATFORM_PMU_READYQUEUE_SIZE;
    static constexpr uint32_t kSlotCount = PLATFORM_PMU_SLOT_COUNT;
    static constexpr uint64_t kBackpressureWaitCycles = kPmuQueueBackpressureWaitCycles;

    static DataHeader *header(Context ctx) { return ctx.header; }
    static int ready_thread(Context ctx) { return ctx.thread_idx; }
    static FreeQueue *free_queue(State *state) { return &state->free_queue; }

    static uint64_t current_ptr(State *state) { return state->current_buf_ptr; }
    static void set_current_ptr(State *state, uint64_t ptr) { state->current_buf_ptr = ptr; }
    static uint32_t current_seq(State *state) { return state->current_buf_seq; }
    static void set_current_seq(State *state, uint32_t seq) { state->current_buf_seq = seq; }

    static uint32_t count(Buffer *buffer) { return buffer->count; }
    static void set_count(Buffer *buffer, uint32_t count) { buffer->count = count; }

    static void write_ready_entry(Context ctx, uint32_t tail, uint64_t buffer_ptr, uint32_t buffer_seq) {
        auto &entry = ctx.header->queues[ctx.thread_idx][tail];
        const auto *buffer = reinterpret_cast<const PmuBuffer *>(buffer_ptr);
        const uint32_t count = buffer->count;
        entry.core_index = static_cast<uint16_t>(ctx.core_id);
        entry.record_count = count <= UINT16_MAX ? static_cast<uint16_t>(count) : UINT16_MAX;
        entry.buffer_ptr = buffer_ptr;
        entry.buffer_seq = buffer_seq;
        entry.recording_key = simpler::dfx::device_execution::recording_key();
        entry.execution_sequence = simpler::dfx::device_execution::sequence();
        simpler::dfx::device_execution::count_ready(DfxExecutionFeature::Pmu);
    }

    static void account_dropped(Context, State *state, uint32_t count) {
        pmu_account_lost_records(state->dropped_record_count, count);
    }
    // Reported once per successful commit, with the count read before the
    // ready-queue tail advanced. What reached the host is not derivable from
    // total and dropped: a committed buffer can still be lost afterwards, and
    // only the gap against the host's receipt count shows it.
    static void on_publish_committed(Context, State *state, uint32_t committed) {
        pmu_saturating_add(state->published_record_count, committed);
        pmu_saturating_add(state->published_buffer_count, 1);
    }
    static void on_pop_success(Context, State *state, Buffer *buffer) {
        buffer->recording_key = simpler::dfx::device_execution::recording_key();
        buffer->execution_sequence = simpler::dfx::device_execution::sequence();
        buffer->local_seq = state->current_buf_seq;
    }
    static void on_current_cleared(Context, State *) {}
    static void on_no_replacement(Context, State *) {}
    static void on_null_free_slot(Context, State *) {}
    static void on_enqueue_failed(Context ctx, State *, Buffer *) {
        LOG_ERROR(
            "Thread %d: Core %d failed to enqueue PMU buffer (ready_queue full), data lost!", ctx.thread_idx,
            ctx.core_id
        );
    }
    static void on_switch_complete(Context ctx, State *, Buffer *buffer) {
        if (buffer != nullptr) {
            LOG_DEBUG(
                "Thread %d: Core %d switched to new PMU buffer (addr=0x%lx)", ctx.thread_idx, ctx.core_id,
                reinterpret_cast<uint64_t>(buffer)
            );
        }
    }
};

using PmuEngine = profiling_device::DeviceProfilerEngine<PmuDeviceModule>;

static PmuDeviceModule::Context pmu_context(int core_id, int thread_idx) {
    return PmuDeviceModule::Context{s_pmu_header, thread_idx, core_id};
}

static int enqueue_pmu_ready_buffer(int thread_idx, uint32_t core_index, uint64_t buffer_ptr, uint32_t buffer_seq) {
    return PmuEngine::enqueue_ready(pmu_context(static_cast<int>(core_index), thread_idx), buffer_ptr, buffer_seq);
}

static PmuBuffer *try_pop_pmu_buffer(int core_id, PmuBufferState *state, uint32_t next_seq) {
    return PmuEngine::pop_free(pmu_context(core_id, /*thread_idx=*/0), state, next_seq);
}

// ---------------------------------------------------------------------------
// Internal: switch the current buffer for one core (called from
// complete_record when records[count] hits PLATFORM_PMU_RECORDS_PER_BUFFER)
// ---------------------------------------------------------------------------

static void pmu_switch_buffer(int core_id, int thread_idx) {
    PmuBufferState *state = s_pmu_buffer_states[core_id];
    if (state == nullptr) {
        return;
    }

    PmuEngine::switch_buffer(pmu_context(core_id, thread_idx), state);
}

// ---------------------------------------------------------------------------
// High-level interface
// ---------------------------------------------------------------------------

void pmu_aicpu_init(const uint32_t *physical_core_ids, int num_cores, PmuEventType event_type) {
    void *pmu_base = reinterpret_cast<void *>(get_platform_pmu_base());
    if (pmu_base == nullptr) {
        LOG_ERROR("pmu_aicpu_init: pmu_data_base is NULL");
        simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
        return;
    }
    if (physical_core_ids == nullptr || num_cores < 0 || num_cores > PLATFORM_MAX_CORES) {
        LOG_ERROR("pmu_aicpu_init: invalid physical core list with %d cores", num_cores);
        simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
        return;
    }
    s_pmu_header = reinterpret_cast<PmuDataHeader *>(pmu_base);

    // Resolve per-core PMU MMIO base from physical_core_ids. 0 means "no PMU
    // for this core" (sim or misconfigured) — subsequent record/stop become no-ops.
    // AICore resolves the same value independently at kernel entry from
    // `regs[get_physical_core_id()]`, so no separate AICore-visible table is
    // populated here.
    uint64_t *regs_array = reinterpret_cast<uint64_t *>(get_platform_regs());
    for (int i = 0; i < num_cores; i++) {
        uint64_t reg_addr = regs_array ? regs_array[physical_core_ids[i]] : 0;
        s_pmu_reg_addrs[i] = reg_addr;
        g_pmu_saved_ctrl0[i] = 0;
        g_pmu_saved_ctrl1[i] = 0;
    }
    wmb();

    // Program event selectors and start PMU counters
    const PmuEventConfig *evt = pmu_resolve_event_config_a5(event_type);
    if (evt == nullptr) {
        evt = &PMU_EVENTS_A5_PIPE_UTIL;
    }
    for (int i = 0; i < num_cores; i++) {
        uint64_t reg_addr = s_pmu_reg_addrs[i];
        if (reg_addr == 0) {
            LOG_WARN("pmu_aicpu_init: core %d has no PMU reg_addr, skipping MMIO programming", i);
            g_pmu_ctrl_readback_note[i] =
                diagnostic_terminal_make_note(PMU_NOTE_NO_WINDOW, physical_core_ids[i] & PMU_NOTE_PHYSICAL_MASK);
            continue;
        }
        pmu_program_events(reg_addr, *evt);
        pmu_start(reg_addr, g_pmu_saved_ctrl0[i], g_pmu_saved_ctrl1[i]);
        // Two reads, on this cold path, of the words just written: this
        // architecture gates counting through both control registers, so the
        // note reports the enable only when both carry it. Nothing is written
        // back and no decision is taken from it.
        const uint32_t observed0 = static_cast<uint32_t>(read_reg(reg_addr, RegId::PMU_CTRL_0));
        const uint32_t observed1 = static_cast<uint32_t>(read_reg(reg_addr, RegId::PMU_CTRL_1));
        const bool enabled = (observed0 & REG_MMIO_PMU_CTRL_0_ENABLE_VAL) == REG_MMIO_PMU_CTRL_0_ENABLE_VAL &&
                             (observed1 & REG_MMIO_PMU_CTRL_1_ENABLE_VAL) == REG_MMIO_PMU_CTRL_1_ENABLE_VAL;
        // The payload carries the physical id this core reported — what chose the
        // window, and what no artifact otherwise records — then both observed
        // words above it, each in six bits, which is wider than either enable
        // value.
        const uint32_t payload = (physical_core_ids[i] & PMU_NOTE_PHYSICAL_MASK) |
                                 ((observed0 & 0x3Fu) << PMU_NOTE_PHYSICAL_BITS) |
                                 ((observed1 & 0x3Fu) << (PMU_NOTE_PHYSICAL_BITS + 6));
        g_pmu_ctrl_readback_note[i] = enabled ? diagnostic_terminal_make_note(PMU_NOTE_ENABLED, payload) :
                                                diagnostic_terminal_make_note(PMU_NOTE_DISABLED, payload);
        if (!enabled) simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
    }

    // Pop initial PmuBuffer from each core's free_queue and cache the stable
    // AICore staging ring pointer.
    for (int i = 0; i < num_cores; i++) {
        PmuBufferState *state = get_pmu_buffer_state(pmu_base, i);
        s_pmu_buffer_states[i] = state;
        s_pmu_aicore_rings[i] = reinterpret_cast<PmuAicoreRing *>(state->aicore_ring_ptr);

        // Entry follows the previous operator's producer retirement. Buffer
        // ownership and queue cursors persist; record accounting is per run.
        state->total_record_count = 0;
        state->dropped_record_count = 0;
        state->mismatch_record_count = 0;
        state->published_record_count = 0;
        state->published_buffer_count = 0;
        if (s_run_terminal_bank != 0) {
            simpler::dfx::terminal::begin_run(
                s_run_terminal_bank, PLATFORM_MAX_CORES, i, simpler::dfx::device_execution::recording_key()
            );
            // After the claim, into the entry that claim just stamped: the note
            // belongs to this core's producer and to this recording's key, and
            // `note_run` refuses an entry carrying any other.
            simpler::dfx::terminal::note_run(
                s_run_terminal_bank, PLATFORM_MAX_CORES, i, simpler::dfx::device_execution::recording_key(),
                g_pmu_ctrl_readback_note[i]
            );
        }

        // Keep the buffer this core already holds, or pop the first one.
        //
        // A buffer is only released by a successful enqueue, so a pointer still
        // set here means the previous run could not hand that buffer over — it
        // had nothing to publish, or the ready queue was full. Popping a
        // replacement would strand it: nothing returns it to the free queue,
        // because AICPU is the queue's consumer and never its producer. Reusing
        // it in place is the return, and re-stamping is what makes that safe —
        // the buffer still carries the previous run's identity, and its count
        // must start this run at zero.
        rmb();
        uint64_t retained = state->current_buf_ptr;
        uint32_t head = state->free_queue.head;
        uint32_t tail = state->free_queue.tail;

        if (retained != 0) {
            PmuBuffer *buf = reinterpret_cast<PmuBuffer *>(retained);
            buf->count = 0;
            buf->recording_key = simpler::dfx::device_execution::recording_key();
            buf->execution_sequence = simpler::dfx::device_execution::sequence();
            buf->local_seq = 0;
            wmb();
            state->current_buf_seq = 0;
            LOG_DEBUG("Core %d: reusing retained PMU buffer (addr=0x%lx)", i, retained);
        } else if (head != tail) {
            // The engine's pop stamps identity through on_pop_success.
            (void)try_pop_pmu_buffer(i, state, 0);
        } else {
            LOG_ERROR("Core %d: PMU free_queue is empty during init!", i);
            state->current_buf_ptr = 0;
        }
    }
}

void pmu_aicpu_record_staged_task(
    int core_id, int thread_idx, TaskId task_id, uint32_t func_id, CoreType core_type, uint64_t total_cycles,
    const uint32_t *counters
) {
    if (s_pmu_header == nullptr || core_id < 0 || core_id >= PLATFORM_MAX_CORES || counters == nullptr) {
        return;
    }

    PmuBufferState *state = s_pmu_buffer_states[core_id];
    if (state == nullptr) {
        return;
    }

    // Account the task *before* any drop path so total reflects every task the
    // AICPU tried to record. collected + dropped + mismatch == total invariant on host.
    pmu_saturating_add(state->total_record_count, 1);

    rmb();
    uint64_t cur_ptr = state->current_buf_ptr;
    PmuBuffer *buf = nullptr;
    if (cur_ptr == 0) {
        buf = try_pop_pmu_buffer(core_id, state, state->current_buf_seq);
        if (buf == nullptr) {
            pmu_account_lost_records(state->dropped_record_count, 1);
            wmb();
            return;
        }
        cur_ptr = state->current_buf_ptr;
    } else {
        buf = reinterpret_cast<PmuBuffer *>(cur_ptr);
    }

    // Switch buffer if full (internal — ring address is unchanged)
    if (buf->count >= static_cast<uint32_t>(PLATFORM_PMU_RECORDS_PER_BUFFER)) {
        pmu_switch_buffer(core_id, thread_idx);
        rmb();
        cur_ptr = state->current_buf_ptr;
        if (cur_ptr == 0) {
            buf = try_pop_pmu_buffer(core_id, state, state->current_buf_seq);
            if (buf == nullptr) {
                pmu_account_lost_records(state->dropped_record_count, 1);
                wmb();
                return;
            }
            cur_ptr = state->current_buf_ptr;
        } else {
            buf = reinterpret_cast<PmuBuffer *>(cur_ptr);
        }
    }

    uint32_t idx = buf->count;

    PmuRecord *rec = &buf->records[idx];
    rec->task_id = task_id;
    rec->func_id = func_id;
    rec->core_type = core_type;
    rec->pmu_total_cycles = total_cycles;
    for (int i = 0; i < PMU_COUNTER_COUNT_A5; i++) {
        rec->pmu_counters[i] = counters[i];
    }
    buf->count = idx + 1;

    wmb();
}

void pmu_aicpu_complete_record(
    int core_id, int thread_idx, uint32_t reg_task_id, TaskId task_id, uint32_t func_id, CoreType core_type
) {
    if (s_pmu_header == nullptr || core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
        return;
    }

    PmuBufferState *state = s_pmu_buffer_states[core_id];
    if (state == nullptr) {
        return;
    }

    // Read AICore-published PmuRecord from the stable per-core staging ring.
    // Both refusals below are this run's loss and are counted here, because the
    // commit this call never reaches is where every other outcome is counted.
    PmuAicoreRing *ring = s_pmu_aicore_rings[core_id];
    if (ring == nullptr) {
        pmu_saturating_add(state->total_record_count, 1);
        pmu_account_lost_records(state->dropped_record_count, 1);
        wmb();
        return;
    }
    PmuAicoreSlot *slot = &ring->dual_issue_slots[reg_task_id % PLATFORM_PMU_AICORE_RING_SIZE];

    if (slot->reg_task_id != reg_task_id) {
        // AICore hasn't published this slot yet — hard invariant violation,
        // separate from capacity drops.
        pmu_saturating_add(state->total_record_count, 1);
        pmu_account_lost_records(state->mismatch_record_count, 1);
        wmb();
        return;
    }

    rmb();
    pmu_aicpu_record_staged_task(
        core_id, thread_idx, task_id, func_id, core_type, slot->pmu_total_cycles, slot->pmu_counters
    );
}

void pmu_aicpu_flush_buffers(int thread_idx, const int *cur_thread_cores, int core_num) {
    if (s_pmu_header == nullptr) {
        LOG_ERROR("pmu_aicpu_flush_buffers: PMU not initialized (s_pmu_header=NULL), thread %d", thread_idx);
        return;
    }

    for (int i = 0; i < core_num; i++) {
        int core_id = cur_thread_cores[i];
        if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
            LOG_ERROR(
                "pmu_aicpu_flush_buffers: thread %d got invalid core_id %d (max %d)", thread_idx, core_id,
                PLATFORM_MAX_CORES
            );
            continue;
        }

        PmuBufferState *state = s_pmu_buffer_states[core_id];
        if (state == nullptr) {
            LOG_WARN(
                "pmu_aicpu_flush_buffers: thread %d core %d has no PmuBufferState (skipped during init?)", thread_idx,
                core_id
            );
            continue;
        }

        rmb();
        uint64_t buf_ptr = state->current_buf_ptr;
        if (buf_ptr == 0) {
            // No active buffer — either never allocated or already flushed. Not an error.
            continue;
        }

        PmuBuffer *buf = reinterpret_cast<PmuBuffer *>(buf_ptr);
        if (buf->count == 0) {
            // Active buffer but empty — nothing to flush.
            continue;
        }

        uint32_t seq = state->current_buf_seq;
        // Read before publication: a successful enqueue advances the ready
        // queue tail, after which the host owns this buffer and may recycle it.
        const uint32_t committed = buf->count;
        int rc = enqueue_pmu_ready_buffer(thread_idx, static_cast<uint32_t>(core_id), buf_ptr, seq);
        if (rc == 0) {
            state->current_buf_ptr = 0;
            // The same accounting the buffer-switch path reports, because this
            // commit is the same event. Without it a run that ends with records
            // in its buffer publishes them and tells its terminal it published
            // none, so `total == published + dropped + live` fails for every
            // such run and its accounting reads as unknown.
            pmu_saturating_add(state->published_record_count, committed);
            pmu_saturating_add(state->published_buffer_count, 1);
            wmb();
        } else {
            // ready_queue full at end-of-run: account the loss, but keep the
            // buffer. Clearing the pointer would strand it — the host never saw
            // it, so nothing returns it to the free queue. Retaining it lets the
            // next run's init reuse it in place, which is the only return
            // available to AICPU. Reconcile only faults a retained buffer that
            // still has records, and the count is zeroed below. Previously this
            // reported dropped == flush failures rather than silent leftover.
            LOG_ERROR(
                "Thread %d: Core %d failed to flush PMU buffer (ready_queue full), %u records lost!", thread_idx,
                core_id, buf->count
            );
            pmu_account_lost_records(state->dropped_record_count, buf->count);
            buf->count = 0;
            wmb();
        }
    }
}

void pmu_aicpu_close_run(int core_id) {
    if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
        return;
    }
    PmuBufferState *state = s_pmu_buffer_states[core_id];
    if (state == nullptr) {
        return;
    }

    uint32_t live_at_close = 0;
    const uint64_t held_ptr = state->current_buf_ptr;
    if (held_ptr != 0) {
        live_at_close = reinterpret_cast<const PmuBuffer *>(held_ptr)->count;
    }

    DiagnosticRunTerminalCounts counts{};
    counts.total = state->total_record_count;
    // A record lost to the ring/task_id invariant is lost to this run just as a
    // dropped one is; both are reported, neither is reconstructed. The sum is
    // formed with the same clamp its terms use: two counters below the sentinel
    // can still add past it, and a wrapped sum would read as a balanced run.
    counts.dropped = diagnostic_terminal_add_u32(state->dropped_record_count, state->mismatch_record_count);
    counts.published_records = state->published_record_count;
    counts.published_buffers = state->published_buffer_count;
    counts.live_at_close = live_at_close;

    simpler::dfx::terminal::publish(
        s_run_terminal_bank, PLATFORM_MAX_CORES, core_id, simpler::dfx::device_execution::recording_key(), counts
    );
}

void pmu_aicpu_finalize(const int *cur_thread_cores, int core_num) {
    if (s_pmu_header == nullptr) {
        return;
    }
    for (int i = 0; i < core_num; i++) {
        int core_id = cur_thread_cores[i];
        if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
            LOG_ERROR("pmu_aicpu_finalize: invalid core_id %d (max %d)", core_id, PLATFORM_MAX_CORES);
            continue;
        }
        uint64_t reg_addr = s_pmu_reg_addrs[core_id];
        // The word this writes back is the one this run's own init read. Runs
        // reach a device operator serially — a run's teardown precedes its
        // successor's bring-up — so no successor is counting through this
        // window yet, and a core the init skipped has no window to close.
        if (reg_addr != 0) {
            // Read before the restore, so these are the words the run's tasks
            // ran under rather than the words the restore leaves. Two reads,
            // once per core per run, on a teardown path; no decision is taken
            // from them and nothing is written back from them.
            //
            // This is the task-time half of the window's evidence: the init
            // note says both enables were there before any task ran, and this
            // says whether they were still there once every task had. Together
            // they separate a window that was never armed from one that lost
            // its arming during the run from one that kept it — which is as far
            // as a register observation reaches, since neither says whether the
            // AICore opened its own per-task gate.
            const uint32_t observed0 = static_cast<uint32_t>(read_reg(reg_addr, RegId::PMU_CTRL_0));
            const uint32_t observed1 = static_cast<uint32_t>(read_reg(reg_addr, RegId::PMU_CTRL_1));
            // The physical id is read back out of the init note rather than
            // kept in a second global: the init wrote it there, and only a core
            // whose init ran reaches here with a window.
            const uint32_t init_note = g_pmu_ctrl_readback_note[core_id];
            const uint32_t payload = (diagnostic_terminal_note_payload(init_note) & PMU_NOTE_PHYSICAL_MASK) |
                                     ((observed0 & 0x3Fu) << PMU_NOTE_PHYSICAL_BITS) |
                                     ((observed1 & 0x3Fu) << (PMU_NOTE_PHYSICAL_BITS + 6));
            // Decided by the close words alone. Folding the init code in would
            // make one count answer two questions — "it was never enabled" and
            // "it stopped being enabled" would both read `lost` — which is the
            // distinction this observation exists to draw. The init code stays
            // in its own field for the reader to pair with this one.
            const bool held = (observed0 & REG_MMIO_PMU_CTRL_0_ENABLE_VAL) == REG_MMIO_PMU_CTRL_0_ENABLE_VAL &&
                              (observed1 & REG_MMIO_PMU_CTRL_1_ENABLE_VAL) == REG_MMIO_PMU_CTRL_1_ENABLE_VAL;
            if (!held) simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::Pmu, -1);
            if (s_run_terminal_bank != 0 && diagnostic_terminal_note_code(init_note) != PMU_NOTE_NO_WINDOW) {
                // Into the entry this core's own init claimed and stamped, in
                // the field reserved for a second observation so the init one
                // survives; `note_run_close` refuses an entry carrying any
                // other recording, so a close arriving for a run whose entry a
                // successor already took writes nothing.
                simpler::dfx::terminal::note_run_close(
                    s_run_terminal_bank, PLATFORM_MAX_CORES, core_id, simpler::dfx::device_execution::recording_key(),
                    diagnostic_terminal_make_note(held ? PMU_NOTE_HELD : PMU_NOTE_LOST, payload)
                );
            }
            pmu_stop(reg_addr, g_pmu_saved_ctrl0[core_id], g_pmu_saved_ctrl1[core_id]);
        }
    }
}

void pmu_aicpu_close_run_cores(const int32_t *core_ids, int32_t core_num) {
    if (core_ids == nullptr || core_num <= 0) return;
    for (int32_t i = 0; i < core_num; i++)
        pmu_aicpu_close_run(static_cast<int>(core_ids[i]));
}
