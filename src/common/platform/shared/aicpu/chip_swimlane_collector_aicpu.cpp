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
 * @file chip_swimlane_collector_aicpu.cpp
 * @brief AICPU performance data collection implementation (SPSC free queue)
 *
 * Uses per-core ChipSwimlaneAicpuTaskPool with SPSC free queues for O(1) buffer switching.
 * Host memory manager dynamically allocates replacement buffers and pushes
 * them into the free_queue. Device pops from free_queue when switching.
 */

#include "aicpu/chip_swimlane_collector_aicpu.h"

#include <cinttypes>
#include <cstring>

#include "aicpu/cache_maintenance.h"
#include "aicpu/platform_regs.h"
#include "aicpu/profiler_device_engine.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/unified_log.h"

// Cached pointers for hot-path access (set during init). Phase metadata
// (num_sched_phase_threads, num_orch_phase_threads, num_phase_cores,
// core_to_thread[]) lives inside ChipSwimlaneDataHeader after the phase-header
// merge; we keep a separate bool so phase-gated paths can check init-ran
// without re-reading the device-shared header.
static ChipSwimlaneDataHeader *s_chip_swimlane_header = nullptr;
static bool s_phase_initialized = false;
static bool s_self_scheduled_cores = false;

// Per-core ChipSwimlaneAicpuTaskPool cache
static ChipSwimlaneAicpuTaskPool *s_aicpu_task_pools[PLATFORM_MAX_CORES] = {};

// Per-core ChipSwimlaneAicoreTaskPool cache (lives in the same shared region;
// host writes initial pool + the rotation channel that AICore polls).
//
// All AICore-side bookkeeping (rotation channel, free queue,
// total_record_count, current_buf_seq) is owned by this shared struct — see
// chip_swimlane_profiling.h. We deliberately do not keep AICPU-process-local
// mirror counters because the struct's volatile fields are the single
// source of truth across init/complete/rotate/flush. The high-water-mark
// formula `total_record_count - current_buf_seq * BUFFER_SIZE` correctly
// handles the failed-rotation case (free_queue empty or ready_queue full)
// since current_buf_seq only bumps on a successful rotation.
static ChipSwimlaneAicoreTaskPool *s_aicore_task_pools[PLATFORM_MAX_CORES] = {};

// Per-core AICPU-side dispatch count. Incremented on every
// `chip_swimlane_aicpu_on_aicore_dispatch` call (= once per AICore dispatch).
// When the pre-bump value is a non-zero multiple of PLATFORM_AICORE_BUFFER_SIZE,
// AICPU rotates the AICore buffer before the upcoming write_reg(DATA_MAIN_BASE).
// Single-writer per cell (the scheduler thread that owns the core).
static uint32_t s_aicore_dispatched_count[PLATFORM_MAX_CORES] = {};

// Per-core deferred AICore old-buffer enqueue (ACK-gate for the FIN-before-record
// window). The tensormap_and_ringbuffer AICore executor writes FIN before the
// swimlane record, so releasing a just-filled buffer on the FIN that gated the
// boundary dispatch could publish a buffer whose tail record has not drained
// yet. Instead the rotation stashes the old buffer here and it is released only
// once AICore ACKs the first task of the NEW buffer (reg_task_id == gate): by
// AICore's single-threaded program order that ACK proves the old buffer's last
// record dcci+dsb has landed. host_build_graph writes the record before FIN, so
// it has no such window — it never wires the ACK hook and its stashed buffer is
// released by the next-rotation / run-end backstop instead. Single-writer per
// cell (the scheduler thread that owns the core).
struct AicorePendingEnqueue {
    uint64_t buf_ptr = 0;  // 0 == nothing pending
    uint32_t buf_seq = 0;
    uint32_t gate_reg_task_id = 0;
    uint32_t record_count = 0;  // records actually written into buf_ptr
};
static AicorePendingEnqueue s_aicore_pending_enqueue[PLATFORM_MAX_CORES] = {};

// Per-core cached current-records-buffer pointer. Written by AICPU when
// rotating buffers from inside `complete_record`. AICore writes to its own
// per-core ChipSwimlaneAicoreTaskBuffer (host-allocated, AICPU rotates) and AICPU
// never reads from it on the hot path.
static ChipSwimlaneAicpuTaskBuffer *s_current_aicpu_task_buffers[PLATFORM_MAX_CORES] = {};

// Per-thread sched-phase pool/buffer caches (per-scheduler-thread)
static ChipSwimlaneAicpuSchedPhasePool *s_sched_phase_pools[PLATFORM_MAX_AICPU_THREADS] = {};
static ChipSwimlaneAicpuSchedPhaseBuffer *s_current_sched_phase_buffers[PLATFORM_MAX_AICPU_THREADS] = {};

// Per-thread orch-phase pool/buffer caches (one orch thread).
static ChipSwimlaneAicpuOrchPhasePool *s_orch_phase_pools[PLATFORM_MAX_AICPU_THREADS] = {};
static ChipSwimlaneAicpuOrchPhaseBuffer *s_current_orch_phase_buffers[PLATFORM_MAX_AICPU_THREADS] = {};

static int s_orch_thread_idx = -1;

// chip swimlane platform state. Published by the host (via dlsym'd setters on sim)
// or by the AICPU kernel entry (onboard) before perf init runs, so downstream
// perf code can discover enablement + device-base without reading the generic
// Runtime struct. Two channels (mirrors PMU):
//   - g_enable_chip_swimlane (bool) — set at kernel entry from the bitmask bit
//   - g_chip_swimlane_level (ChipSwimlaneLevel) — latched by
//     chip_swimlane_aicpu_init from this invocation's descriptor so
//     `>= SCHEDULE_TIMING / SCHED_PHASES / ORCH_PHASES` gates have the granular
//     value (exposed via get_chip_swimlane_level()).
static uint64_t g_platform_chip_swimlane_base = 0;
static bool g_enable_chip_swimlane = false;
static ChipSwimlaneLevel g_chip_swimlane_level = ChipSwimlaneLevel::DISABLED;

// AICore rotation-table device pointer (= KernelArgs::chip_swimlane_aicore_rotation_table).
// Published by the host (sim: dlsym'd setter; onboard: from k_args via the
// kernel entry); AICPU init walks it to fill per-core &rotation addresses.
static uint64_t g_platform_chip_swimlane_aicore_rotation_table = 0;

extern "C" void set_platform_chip_swimlane_base(uint64_t chip_swimlane_data_base) {
    g_platform_chip_swimlane_base = chip_swimlane_data_base;
}

// This run's terminal-snapshot bank, resolved by the host from the run's actual
// pipeline slot. Zero when the host published none, which makes every close a
// no-op — the device never derives a bank from a slot it does not have.
static uint64_t g_platform_chip_swimlane_run_terminal_bank = 0;

extern "C" void set_platform_chip_swimlane_run_terminal_bank(uint64_t bank_addr) {
    g_platform_chip_swimlane_run_terminal_bank = bank_addr;
}
extern "C" uint64_t get_platform_chip_swimlane_base() { return g_platform_chip_swimlane_base; }
extern "C" void set_chip_swimlane_enabled(bool enable) {
    // Every launch publishes its enable bit before the onboard affinity barrier
    // or before sim threads start. Disabled launches skip profiling init, so
    // all phase-writer state must be invalidated at this common entry point.
    g_enable_chip_swimlane = enable;
    g_chip_swimlane_level = ChipSwimlaneLevel::DISABLED;
    s_phase_initialized = false;
    s_chip_swimlane_header = nullptr;
    s_orch_thread_idx = -1;
    for (int t = 0; t < PLATFORM_MAX_AICPU_THREADS; t++) {
        s_sched_phase_pools[t] = nullptr;
        s_current_sched_phase_buffers[t] = nullptr;
        s_orch_phase_pools[t] = nullptr;
        s_current_orch_phase_buffers[t] = nullptr;
    }
}
extern "C" bool is_chip_swimlane_enabled() { return g_enable_chip_swimlane; }

static bool g_chip_swimlane_recorded_window = false;

void set_chip_swimlane_recorded_window(bool recorded_window) { g_chip_swimlane_recorded_window = recorded_window; }

bool is_chip_swimlane_recorded_window() { return g_chip_swimlane_recorded_window; }

static uint64_t chip_swimlane_buffer_routing_key() { return simpler::dfx::device_execution::recording_key(); }

// Copy one producer's settled counters into its terminal entry and publish it.
//
// Called at that producer's last write of the run, after every path that can
// still change `total` or `dropped`. The entry is one cache line and this
// producer is its only writer, so the flush — which rounds to whole lines —
// writes back nothing another producer owns. `recording_key` is stored last among
// the three fields, but that ordering carries no publication guarantee on its
// own: the host reads this only after the run's completion fence, never
// concurrently.
static void close_run_terminal(int producer_index, const ChipSwimlaneActiveHead *head) {
    if (g_platform_chip_swimlane_run_terminal_bank == 0 || head == nullptr) return;
    if (producer_index < 0 || producer_index >= PLATFORM_RUN_TERMINAL_PRODUCERS) return;
    const uint64_t recording_key = chip_swimlane_buffer_routing_key();
    // Zero is the "no snapshot" state; a run without an identity leaves the
    // entry as it is rather than claiming this bank.
    if (recording_key == 0) return;

    ChipSwimlaneRunTerminal *entry = get_run_terminal(
        reinterpret_cast<ChipSwimlaneRunTerminal *>(g_platform_chip_swimlane_run_terminal_bank), producer_index
    );
    entry->total = head->total_record_count;
    entry->dropped = head->dropped_record_count;
    entry->published_records = head->published_record_count;
    entry->published_buffers = head->published_buffer_count;
    entry->live_at_close = head->live_record_count;
    entry->recording_key = recording_key;
    wmb();
    cache_flush_range(entry, sizeof(ChipSwimlaneRunTerminal));
}
extern "C" void set_platform_chip_swimlane_aicore_rotation_table(uint64_t table_addr) {
    g_platform_chip_swimlane_aicore_rotation_table = table_addr;
}
extern "C" uint64_t get_platform_chip_swimlane_aicore_rotation_table() {
    return g_platform_chip_swimlane_aicore_rotation_table;
}
ChipSwimlaneLevel get_chip_swimlane_level() { return g_chip_swimlane_level; }

static constexpr uint64_t kChipSwimlaneQueueBackpressureWaitCycles = PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES;

void chip_swimlane_aicpu_note_execution_status(int32_t status) {
    simpler::dfx::device_execution::note_feature_status(DfxExecutionFeature::ChipSwimlane, status);
}

extern "C" int32_t
configure_dfx_execution_aicpu(uint64_t control_addr, uint64_t recording_key, uint32_t enabled_features) {
    return simpler::dfx::device_execution::begin(control_addr, recording_key, enabled_features);
}

extern "C" void aicpu_finish_dfx_execution(int32_t native_status) {
    if (simpler::dfx::device_execution::sequence() == 0) return;
    uint64_t dropped_records = 0;
    if (simpler::dfx::device_execution::enabled(DfxExecutionFeature::ChipSwimlane) &&
        s_chip_swimlane_header != nullptr) {
        auto *base = reinterpret_cast<void *>(g_platform_chip_swimlane_base);
        // The shared heads are AICPU-owned. AICore writes records in the
        // payload only, so this does not read unretired AICore buffers.
        for (int core = 0; core < PLATFORM_MAX_CORES; ++core) {
            dropped_records += get_perf_buffer_state(base, core)->head.dropped_record_count;
            dropped_records += get_aicore_buffer_state(base, core)->head.dropped_record_count;
        }
        for (int thread = 0; thread < PLATFORM_MAX_AICPU_THREADS; ++thread) {
            dropped_records += get_sched_phase_buffer_state(base, thread)->head.dropped_record_count;
            dropped_records += get_orch_phase_buffer_state(base, thread)->head.dropped_record_count;
        }
    }
    simpler::dfx::device_execution::count_dropped(DfxExecutionFeature::ChipSwimlane, dropped_records);
    finish_dfx_execution_aicpu(native_status);
}

template <typename BufferT>
struct ChipSwimlaneDeviceModule {
    struct Context {
        ChipSwimlaneDataHeader *header;
        int thread_idx;
        uint32_t core_index;
        ChipSwimlaneBufferKind kind;
        BufferT **current_buf;
    };

    using DataHeader = ChipSwimlaneDataHeader;
    using State = ChipSwimlaneAicpuTaskPool;
    using FreeQueue = ChipSwimlaneFreeQueue;
    using Buffer = BufferT;

    static constexpr uint32_t kReadyQueueSize = PLATFORM_PROF_READYQUEUE_SIZE;
    static constexpr uint32_t kSlotCount = PLATFORM_PROF_SLOT_COUNT;
    static constexpr uint64_t kBackpressureWaitCycles = kChipSwimlaneQueueBackpressureWaitCycles;

    static DataHeader *header(Context ctx) { return ctx.header; }
    static int ready_thread(Context ctx) { return ctx.thread_idx; }
    static FreeQueue *free_queue(State *state) { return &state->free_queue; }

    static uint64_t current_ptr(State *state) { return state->head.current_buf_ptr; }
    static void set_current_ptr(State *state, uint64_t ptr) { state->head.current_buf_ptr = ptr; }
    static uint32_t current_seq(State *state) { return state->head.current_buf_seq; }
    static void set_current_seq(State *state, uint32_t seq) { state->head.current_buf_seq = seq; }

    static uint32_t count(Buffer *buffer) { return buffer->count; }
    static void set_count(Buffer *buffer, uint32_t count) { buffer->count = count; }

    // The ready entry carries the execution's routing identity independently of
    // the payload. The caller snapshots `record_count` while it owns the buffer.
    static void
    write_ready_entry(Context ctx, uint32_t tail, uint64_t buffer_ptr, uint32_t buffer_seq, uint32_t record_count) {
        ctx.header->queues[ctx.thread_idx][tail].core_index = ctx.core_index;
        ctx.header->queues[ctx.thread_idx][tail].kind = ctx.kind;
        ctx.header->queues[ctx.thread_idx][tail].buffer_ptr = buffer_ptr;
        ctx.header->queues[ctx.thread_idx][tail].buffer_seq = buffer_seq;
        ctx.header->queues[ctx.thread_idx][tail].record_count = record_count;
        ctx.header->queues[ctx.thread_idx][tail].recording_key = chip_swimlane_buffer_routing_key();
        ctx.header->queues[ctx.thread_idx][tail].execution_sequence = simpler::dfx::device_execution::sequence();
        simpler::dfx::device_execution::count_ready(DfxExecutionFeature::ChipSwimlane);
    }

    static void account_dropped(Context, State *state, uint32_t count) {
        chip_swimlane_add_saturating(state->head.dropped_record_count, count);
    }
    // One successful ready-queue commit. `saved_count` was read before
    // publication, so it stays valid after the host takes the buffer; a
    // zero-record commit still counts as a handoff.
    static void on_publish_committed(Context, State *state, uint32_t saved_count) {
        chip_swimlane_add_saturating(state->head.published_record_count, saved_count);
        chip_swimlane_add_saturating(state->head.published_buffer_count, 1);
    }
    static const char *phase_label(ChipSwimlaneBufferKind kind) {
        return kind == ChipSwimlaneBufferKind::AicpuOrchPhase ? "orch" : "sched";
    }
    static bool is_phase(Context ctx) {
        return ctx.kind == ChipSwimlaneBufferKind::AicpuSchedPhase ||
               ctx.kind == ChipSwimlaneBufferKind::AicpuOrchPhase;
    }
    static void on_pop_success(Context ctx, State *state, Buffer *buffer) {
        // Stamp the acquiring run before the engine's own `wmb()` publishes the
        // buffer, so identity is visible ahead of the first record and ahead of
        // the `enqueue_ready` that hands the buffer to the host. One hook covers
        // the AICPU task pool and both phase pools; the AICore pool is primed
        // and rotated by AICPU directly and stamped at those sites instead.
        buffer->recording_key = chip_swimlane_buffer_routing_key();
        buffer->execution_sequence = simpler::dfx::device_execution::sequence();
        buffer->local_seq = state->head.current_buf_seq;
        if (ctx.current_buf != nullptr) {
            *ctx.current_buf = buffer;
        }
    }
    static void on_current_cleared(Context ctx, State *) {
        if (ctx.current_buf != nullptr) {
            *ctx.current_buf = nullptr;
        }
    }
    static void on_no_replacement(Context ctx, State *) {
        if (is_phase(ctx)) {
            LOG_WARN(
                "Thread %d: no free %s phase buffer available, dropping records until Host catches up", ctx.thread_idx,
                phase_label(ctx.kind)
            );
        }
    }
    static void on_null_free_slot(Context, State *) {}
    static void on_enqueue_failed(Context ctx, State *, Buffer *) {
        if (is_phase(ctx)) {
            LOG_ERROR(
                "Thread %d: failed to enqueue %s phase buffer for pool %u (queue full), data lost!", ctx.thread_idx,
                phase_label(ctx.kind), ctx.core_index
            );
        } else {
            LOG_ERROR(
                "Thread %d: Core %u failed to enqueue buffer (queue full), data lost!", ctx.thread_idx, ctx.core_index
            );
        }
    }
    static void on_switch_complete(Context ctx, State *, Buffer *buffer) {
        if (buffer == nullptr) {
            return;
        }
        if (is_phase(ctx)) {
            LOG_INFO(
                "Thread %d: switched to new %s phase buffer for pool %u (addr=0x%lx)", ctx.thread_idx,
                phase_label(ctx.kind), ctx.core_index, reinterpret_cast<uint64_t>(buffer)
            );
        } else {
            LOG_INFO(
                "Thread %d: Core %u switched to new buffer (addr=0x%lx)", ctx.thread_idx, ctx.core_index,
                reinterpret_cast<uint64_t>(buffer)
            );
        }
    }
};

using ChipSwimlaneTaskDeviceModule = ChipSwimlaneDeviceModule<ChipSwimlaneAicpuTaskBuffer>;
using ChipSwimlaneTaskEngine = profiling_device::DeviceProfilerEngine<ChipSwimlaneTaskDeviceModule>;

template <typename Buffer>
static typename ChipSwimlaneDeviceModule<Buffer>::Context
l2_buffer_context(int thread_idx, uint32_t core_index, ChipSwimlaneBufferKind kind, Buffer **current_buf) {
    return typename ChipSwimlaneDeviceModule<Buffer>::Context{
        s_chip_swimlane_header, thread_idx, core_index, kind, current_buf
    };
}

static ChipSwimlaneTaskDeviceModule::Context l2_task_context(
    int thread_idx, uint32_t core_index, ChipSwimlaneBufferKind kind, ChipSwimlaneAicpuTaskBuffer **current_buf
) {
    return l2_buffer_context(thread_idx, core_index, kind, current_buf);
}

static bool wait_for_free_queue_entry(ChipSwimlaneFreeQueue *free_queue, uint32_t *head_out, uint32_t *tail_out) {
    return ChipSwimlaneTaskEngine::wait_for_free_queue_entry(free_queue, head_out, tail_out);
}

/**
 * Enqueue ready buffer to per-thread queue
 *
 * @param header ChipSwimlaneDataHeader pointer
 * @param thread_idx AICPU thread index (selects the per-thread ready queue)
 * @param core_index Core index for task entries, or pool ordinal for phase entries
 * @param buffer_ptr Device pointer to the full buffer
 * @param buffer_seq Sequence number for ordering
 * @param record_count Records this buffer carries, read before publication
 * @param kind Buffer kind discriminator (see ChipSwimlaneBufferKind)
 * @return 0 on success, -1 if queue full
 *
 * No default for `record_count`: a hand-off whose count the host cannot later
 * read is the case the field exists for, so every caller states it.
 */
static int enqueue_ready_buffer(
    ChipSwimlaneDataHeader *header, int thread_idx, uint32_t core_index, uint64_t buffer_ptr, uint32_t buffer_seq,
    uint32_t record_count, ChipSwimlaneBufferKind kind
) {
    auto ctx = ChipSwimlaneTaskDeviceModule::Context{header, thread_idx, core_index, kind, nullptr};
    return ChipSwimlaneTaskEngine::enqueue_ready(ctx, buffer_ptr, buffer_seq, record_count);
}

static ChipSwimlaneAicpuTaskBuffer *
try_pop_records_buffer(int core_id, ChipSwimlaneAicpuTaskPool *state, uint32_t next_seq) {
    return ChipSwimlaneTaskEngine::pop_free(
        l2_task_context(
            /*thread_idx=*/0, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicpuTask,
            &s_current_aicpu_task_buffers[core_id]
        ),
        state, next_seq
    );
}

void chip_swimlane_aicpu_use_self_scheduled_cores() { s_self_scheduled_cores = true; }

void chip_swimlane_aicpu_init(int worker_count, ChipSwimlaneLevel level) {
    // Each profiled launch starts counting AICore dispatches from 0 so the rotation boundary check
    // (count % BUFFER_SIZE == 0) lands on the right dispatches. Stale values
    // from a prior launch would skip the first rotation (count already past a
    // boundary) or trigger one prematurely. The deferred-enqueue stash must be
    // cleared too: a prior launch that ended with a buffer still stashed (gate
    // ACK never observed, or run-end flush hit a full queue) would otherwise
    // leave a dangling buf_ptr that a matching reg_task_id in this launch could
    // flush — freeing a buffer that no longer belongs to us.
    for (int i = 0; i < PLATFORM_MAX_CORES; i++) {
        s_aicore_dispatched_count[i] = 0;
        s_aicore_pending_enqueue[i] = AicorePendingEnqueue{};
    }

    void *chip_swimlane_base = reinterpret_cast<void *>(g_platform_chip_swimlane_base);
    if (chip_swimlane_base == nullptr) {
        LOG_ERROR("chip_swimlane_data_base is NULL, cannot initialize profiling");
        return;
    }

    s_chip_swimlane_header = get_chip_swimlane_header(chip_swimlane_base);

    // Every pool head's record accounting starts this run at zero, before any
    // buffer is acquired and before the handshake that lets producers run.
    //
    // The host cannot do this once a successor may arm while its predecessor is
    // still producing: that write would land mid-flight and zero counters the
    // predecessor is still advancing. Here it is ordered by the device itself --
    // this runs on the leader, before `hs_setup_done_`, so it happens-before
    // every producer thread of this run, and after the previous run's producers
    // are gone with their op.
    //
    // All five fields together: `published + live + dropped == total` is a
    // per-run identity, so clearing part of it would leave this run comparing a
    // fresh total against carried-over published records. The whole platform
    // grid, not this run's shape: a run that uses fewer cores or a lower level
    // than the one before it must not inherit the heads that run dirtied, and
    // the phase pools have no device initializer at all below `SCHED_PHASES`.
    // Independent of acquisition success for the same reason -- a head whose
    // free queue is empty still carries the previous run's counts.
    //
    // `current_buf_ptr`, `current_buf_seq` and the free queues are deliberately
    // untouched: they carry retained-buffer ownership, and AICPU is the free
    // queue's consumer and never its producer, so clearing them would strand a
    // buffer the previous run could not hand over.
    auto reset_head_counters = [](ChipSwimlaneActiveHead &head) {
        head.total_record_count = 0;
        head.dropped_record_count = 0;
        head.live_record_count = 0;
        head.published_record_count = 0;
        head.published_buffer_count = 0;
    };
    for (int i = 0; i < PLATFORM_MAX_CORES; i++) {
        reset_head_counters(get_perf_buffer_state(chip_swimlane_base, i)->head);
        reset_head_counters(get_aicore_buffer_state(chip_swimlane_base, i)->head);
    }
    for (int t = 0; t < PLATFORM_MAX_AICPU_THREADS; t++) {
        reset_head_counters(get_sched_phase_buffer_state(chip_swimlane_base, t)->head);
        reset_head_counters(get_orch_phase_buffer_state(chip_swimlane_base, t)->head);
    }
    wmb();

    // Declare which hand-off schema this producer writes, before any entry is
    // published under it. The host zeroes this region at allocation, so a
    // producer whose build predates the identity fields leaves it zero and the
    // host refuses to read those bytes as a run id.
    s_chip_swimlane_header->handoff_schema = kChipSwimlaneHandoffSchema;
    wmb();

    // The caller supplies this invocation's published descriptor value. The
    // shared collector header is not a per-run configuration carrier.
    g_chip_swimlane_level = level;
    s_self_scheduled_cores = false;

    LOG_INFO(
        "Initializing performance profiling for %d cores (free queue), chip_swimlane_level=%u", worker_count,
        static_cast<uint32_t>(g_chip_swimlane_level)
    );

    // Populate the per-core AICore head device-address table. AICore reads
    // `chip_swimlane_aicore_rotation_table[block_idx]` from KernelArgs to find
    // its `ChipSwimlaneActiveHead` cache line; the table itself is
    // host-allocated, but the entries are device-internal addresses
    // (`&ac_state->head`) that the host would otherwise have to translate
    // from host-mapped to device-mapped. AICPU already runs on the device,
    // so it can write the addresses directly without any translation — that
    // keeps the host side decoupled from the AICore shared-memory layout.
    uint64_t *head_table = reinterpret_cast<uint64_t *>(g_platform_chip_swimlane_aicore_rotation_table);

    // Pop first buffer from free_queue for each core
    for (int i = 0; i < worker_count; i++) {
        ChipSwimlaneAicpuTaskPool *state = get_perf_buffer_state(chip_swimlane_base, i);
        ChipSwimlaneAicoreTaskPool *ac_state = get_aicore_buffer_state(chip_swimlane_base, i);

        s_aicpu_task_pools[i] = state;
        s_aicore_task_pools[i] = ac_state;

        if (head_table != nullptr) {
            head_table[i] = reinterpret_cast<uint64_t>(&ac_state->head);
        }

        // Pop the first buffer, or keep the one this pool already holds.
        //
        // A buffer is only released by a successful enqueue, so a pointer still
        // set here means the previous run could not hand that buffer over —
        // it had nothing to publish, or the ready queue was full. Popping a
        // replacement would strand it: nothing returns it to the free queue,
        // because AICPU is the queue's consumer and never its producer. Reusing
        // it in place is the return. Re-stamping is what makes that safe: the
        // buffer still carries the previous run's identity, and its count must
        // start this run at zero.
        rmb();
        uint64_t buf_ptr = state->head.current_buf_ptr;
        bool reused = buf_ptr != 0;
        uint32_t head = state->free_queue.head;
        uint32_t tail = state->free_queue.tail;

        if (reused || head != tail) {
            if (!reused) {
                buf_ptr = state->free_queue.buffer_ptrs[head % PLATFORM_PROF_SLOT_COUNT];
                rmb();
                state->free_queue.head = head + 1;
            }

            // This acquisition bypasses the engine, so it stamps the run
            // identity itself — `on_pop_success` only covers buffers the engine
            // hands out. Without it a run that never rotates publishes records
            // under whatever the storage last held: zero on a fresh allocation,
            // and the *previous* run's recording on a reused one.
            ChipSwimlaneAicpuTaskBuffer *buf = reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(buf_ptr);
            buf->count = 0;
            buf->recording_key = chip_swimlane_buffer_routing_key();
            buf->execution_sequence = simpler::dfx::device_execution::sequence();
            buf->local_seq = 0;
            wmb();
            state->head.current_buf_ptr = buf_ptr;
            state->head.current_buf_seq = 0;
            wmb();
            s_current_aicpu_task_buffers[i] = buf;

            LOG_DEBUG(
                "Core %d: %s task buffer (addr=0x%lx)", i, reused ? "reusing retained" : "popped initial", buf_ptr
            );
        } else {
            LOG_ERROR("Core %d: free_queue is empty during init!", i);
            state->head.current_buf_ptr = 0;
            s_current_aicpu_task_buffers[i] = nullptr;
        }

        // Prime the AICore head channel, or keep the buffer this pool already
        // holds — same retention rule as the task pool above, for the same
        // reason: only a successful enqueue releases a buffer, so a pointer
        // still set here is one the previous run could not hand over.
        // Seq starts at 0; AICore's local `cached_buf_seq` defaults to
        // UINT32_MAX so the first record_task call observes a mismatch and
        // loads the buffer.
        rmb();
        uint64_t ac_buf_ptr = ac_state->head.current_buf_ptr;
        const bool ac_reused = ac_buf_ptr != 0;
        uint32_t ac_head = ac_state->free_queue.head;
        uint32_t ac_tail = ac_state->free_queue.tail;
        if (ac_reused || ac_head != ac_tail) {
            if (!ac_reused) {
                ac_buf_ptr = ac_state->free_queue.buffer_ptrs[ac_head % PLATFORM_PROF_SLOT_COUNT];
                rmb();
                ac_state->free_queue.head = ac_head + 1;
            }
            // Same publish pattern as aicore_rotate: the buffer's own contents
            // first, then a fence, then ptr, then seq. AICore lazy-resolves the
            // head on its first task, so for `count` the ordering would matter
            // only if AICore ever started polling before the first dispatch —
            // but the run identity must precede visibility regardless, because
            // AICore cannot read it from the AICPU SO and a buffer published
            // before it is stamped would attribute its records to whatever the
            // storage last held.
            ChipSwimlaneAicoreTaskBuffer *ac_buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(ac_buf_ptr);
            ac_buf->count = 0;
            ac_buf->recording_key = chip_swimlane_buffer_routing_key();
            ac_buf->execution_sequence = simpler::dfx::device_execution::sequence();
            ac_buf->local_seq = 0;
            // Covers a predecessor that never reached its flush — a kernel the
            // op-execute watchdog reaped mid-run leaves `live` describing records
            // in a buffer this run is about to reuse. Every path that does reach
            // flush already zeroes it in take_aicore_live_count, so this is
            // unreachable from any completed run.
            ac_state->head.live_record_count = 0;
            wmb();
            ac_state->head.current_buf_ptr = ac_buf_ptr;
            wmb();
            ac_state->head.current_buf_seq = 0;
            wmb();
            LOG_DEBUG("Core %d: primed AICore head with buf=0x%lx, seq=0", i, ac_buf_ptr);
        } else {
            LOG_ERROR("Core %d: AICore free_queue is empty during init!", i);
            ac_state->head.current_buf_ptr = 0;
            ac_state->head.current_buf_seq = 0;
            wmb();
        }
    }

    wmb();

    LOG_INFO("Performance profiling initialized for %d cores (with AICore rotation)", worker_count);
}

/**
 * Internal records-buffer rotation. Called from `chip_swimlane_aicpu_complete_task`
 * after a record is committed and the buffer hits capacity. Only swaps an
 * AICPU-private records pointer — AICore reads from a stable ring and is
 * unaffected by this call.
 */
static void switch_task_buffer(int core_id, int thread_idx) {
    ChipSwimlaneAicpuTaskPool *state = s_aicpu_task_pools[core_id];
    if (state == nullptr) {
        return;
    }

    auto *full_buf = s_current_aicpu_task_buffers[core_id];
    if (full_buf == nullptr) {
        return;
    }
    LOG_INFO("Thread %d: Core %d buffer is full (count=%u)", thread_idx, core_id, full_buf->count);
    ChipSwimlaneTaskEngine::switch_buffer(
        l2_task_context(
            thread_idx, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicpuTask,
            &s_current_aicpu_task_buffers[core_id]
        ),
        state
    );
}

// Release a deferred AICore buffer (stashed by aicore_rotate) to the ready
// queue. Shared by the ACK hook (prompt release), the next-rotation backstop,
// and run-end flush. No-op when nothing is pending. On ready-queue-full the
// buffer stays stashed for a later retry; the same no-double-count rationale as
// the rotation queue-full branch applies (reconcile reports silent_loss).
// Take the current buffer's record count and reset the live counter, charging
// anything above capacity to `dropped`.
//
// The excess is real loss, and this is the first point at which it is countable.
// A rotation that finds no free buffer returns with the old buffer still active,
// so AICore keeps dispatching into a full buffer and its slot guard refuses the
// writes past the end. `aicore_rotate` cannot charge those when it fails —
// it does not yet know how many will follow — so the overflow accumulates in
// `live_record_count` and is settled here.
//
// This is what replaces `total_record_count - current_buf_seq * BUFFER_SIZE`.
// That derivation was only correct while every rotation had been full and while
// both operands were reset together each run; the count is now tracked instead
// of inferred, so neither premise is needed.
static uint32_t take_aicore_live_count(ChipSwimlaneAicoreTaskPool *ac_state) {
    uint32_t live = ac_state->head.live_record_count;
    if (live > static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE)) {
        chip_swimlane_add_saturating(
            ac_state->head.dropped_record_count, live - static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE)
        );
        live = static_cast<uint32_t>(PLATFORM_AICORE_BUFFER_SIZE);
    }
    ac_state->head.live_record_count = 0;
    wmb();
    return live;
}

static void publish_aicore_pending_buffer(int core_id, int thread_idx) {
    AicorePendingEnqueue &pe = s_aicore_pending_enqueue[core_id];
    if (pe.buf_ptr == 0) {
        return;
    }
    ChipSwimlaneAicoreTaskBuffer *old_buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(pe.buf_ptr);
    old_buf->count = pe.record_count;
    wmb();
    int rc = enqueue_ready_buffer(
        s_chip_swimlane_header, thread_idx, core_id, pe.buf_ptr, pe.buf_seq, pe.record_count,
        ChipSwimlaneBufferKind::AicoreTask
    );
    if (rc != 0) {
        LOG_ERROR(
            "Thread %d: Core %d failed to enqueue deferred AICore buffer (queue full); will retry at flush", thread_idx,
            core_id
        );
        return;
    }
    ChipSwimlaneAicoreTaskPool *ac_state = s_aicore_task_pools[core_id];
    if (ac_state != nullptr) {
        chip_swimlane_add_saturating(ac_state->head.published_record_count, pe.record_count);
        chip_swimlane_add_saturating(ac_state->head.published_buffer_count, 1);
        wmb();
    }
    pe.buf_ptr = 0;
}

// Rotate the AICore buffer for `core_id` at a PLATFORM_AICORE_BUFFER_SIZE
// dispatch boundary: pop a fresh buffer from free_queue, publish it via the head
// channel, and DEFER the just-filled buffer's enqueue via
// s_aicore_pending_enqueue (see that declaration for the FIN-before-record
// rationale). `new_buf_first_reg_task_id` is the reg_task_id of the boundary
// dispatch — the first task written into the new buffer — used as the ACK gate
// that later releases the stashed buffer. On success bumps
// `ac_state->head.current_buf_seq`; on empty free queue the old buffer is kept
// active in place (AICore overflows it, drop count grows).
static void aicore_rotate(int core_id, int thread_idx, uint32_t new_buf_first_reg_task_id) {
    ChipSwimlaneAicoreTaskPool *ac_state = s_aicore_task_pools[core_id];
    if (ac_state == nullptr) {
        return;
    }

    uint64_t old_buf_ptr = ac_state->head.current_buf_ptr;
    uint32_t seq = ac_state->head.current_buf_seq;

    uint32_t head = 0;
    uint32_t tail = 0;
    if (!wait_for_free_queue_entry(&ac_state->free_queue, &head, &tail)) {
        // No replacement available — AICore continues to write into the old
        // buffer; its slot counter will hit BUFFER_SIZE and the slot guard
        // silently drops further records. We deliberately do NOT bump
        // dropped_record_count here: AICPU has no precise view of how many
        // tasks will actually fall in this gap before the run ends. The
        // pre-emptive BUFFER_SIZE bump that used to live here over-counted
        // when the run ended early — the old buffer's already-written
        // records still flushed (counted toward `collected`), and the
        // pre-emptive bump on top of that broke the
        // `collected + dropped == total` reconcile invariant. The drop is
        // visible at reconcile time as silent loss
        // (`total - collected - dropped > 0`) and the WARN below records
        // the failure mode.
        LOG_WARN(
            "Thread %d: Core %d AICore free_queue empty at rotation; AICore slot guard will drop overflow records",
            thread_idx, core_id
        );
        return;
    }

    uint64_t new_buf_ptr = ac_state->free_queue.buffer_ptrs[head % PLATFORM_PROF_SLOT_COUNT];
    rmb();
    if (new_buf_ptr == 0) {
        LOG_WARN(
            "Thread %d: Core %d AICore free_queue returned a null buffer at rotation; keeping old buffer active",
            thread_idx, core_id
        );
        return;
    }

    // Defer the just-filled buffer's enqueue behind the ACK gate instead of
    // handing it to the host now (see s_aicore_pending_enqueue). First drain any
    // buffer still stashed from a prior rotation whose gate ACK was never
    // observed: its gate task completed a full BUFFER_SIZE batch ago, so it is
    // long safe to release. If that drain fails (ready queue full) the older
    // buffer is overwritten below and shows up as silent_loss at reconcile —
    // the same lossy regime the pre-defer code hit on a queue-full enqueue.
    if (old_buf_ptr != 0) {
        publish_aicore_pending_buffer(core_id, thread_idx);
        AicorePendingEnqueue &pe = s_aicore_pending_enqueue[core_id];
        pe.buf_ptr = old_buf_ptr;
        pe.buf_seq = seq;
        pe.gate_reg_task_id = new_buf_first_reg_task_id;
        // Read the count here, while it still describes the buffer being handed
        // over: the dispatches that follow belong to the replacement.
        pe.record_count = take_aicore_live_count(ac_state);
    }

    // Pop next buffer from free_queue and publish via the head channel.
    // Publish order matters: AICore observes head.current_buf_seq change to
    // detect rotation, then reads head.current_buf_ptr. Write ptr first so
    // AICore can never see a new seq with a stale ptr. new_buf->count=0 must
    // also be visible before AICore's slot writes begin, and so must the run
    // identity: AICore cannot read it from the AICPU SO, so AICPU stamps it
    // here, on the same side of the fence as count.
    ac_state->free_queue.head = head + 1;
    ChipSwimlaneAicoreTaskBuffer *new_buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(new_buf_ptr);
    new_buf->count = 0;
    new_buf->recording_key = chip_swimlane_buffer_routing_key();
    new_buf->execution_sequence = simpler::dfx::device_execution::sequence();
    new_buf->local_seq = seq + 1;

    wmb();
    ac_state->head.current_buf_ptr = new_buf_ptr;
    wmb();
    ac_state->head.current_buf_seq = seq + 1;
    wmb();
}

static uint32_t observe_self_scheduled_count(ChipSwimlaneAicoreTaskPool *state) {
    auto *buffer = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(state->head.current_buf_ptr);
    if (buffer == nullptr) return 0;
    cache_invalidate_range(const_cast<const uint32_t *>(&buffer->count), sizeof(buffer->count));
    rmb();
    const uint32_t committed = buffer->count;
    const uint32_t live = state->head.live_record_count;
    if (committed > live) {
        chip_swimlane_add_saturating(state->head.total_record_count, committed - live);
        state->head.live_record_count = committed;
    }
    return committed;
}

void chip_swimlane_aicpu_poll_self_scheduled_cores(int thread_idx, int thread_count, int worker_count) {
    if (!g_enable_chip_swimlane || !s_self_scheduled_cores) return;
    const int lo = static_cast<int>((static_cast<int64_t>(thread_idx) * worker_count) / thread_count);
    const int hi = static_cast<int>((static_cast<int64_t>(thread_idx + 1) * worker_count) / thread_count);
    for (int core = lo; core < hi; ++core) {
        auto *state = s_aicore_task_pools[core];
        if (state == nullptr || observe_self_scheduled_count(state) < PLATFORM_AICORE_BUFFER_SIZE) continue;
        const uint32_t seq = state->head.current_buf_seq;
        aicore_rotate(core, thread_idx, 0);
        // The published count follows every record's writeback. Unlike FIN,
        // it proves the full buffer can be handed off without a later ACK.
        if (state->head.current_buf_seq != seq) publish_aicore_pending_buffer(core, thread_idx);
    }
}

// Pre-dispatch hook. Called from the dispatch path (scheduler_dispatch in
// tensormap_and_ringbuffer; aicpu_executor in host_build_graph) immediately
// before `write_reg(DATA_MAIN_BASE)` for each AICore task. Maintains the
// per-core dispatch count and rotates the AICore buffer when the count is
// about to cross a PLATFORM_AICORE_BUFFER_SIZE boundary.
//
// Race safety: rotation runs before the dispatch register write and publishes
// the new buffer to AICore, but does NOT hand the old buffer to the host here.
// The old buffer is stashed and released only once AICore ACKs the first task
// of the new buffer (chip_swimlane_aicpu_on_aicore_ack) — the completion-before-
// dispatch invariant proves prior tasks FIN'd, but tensormap_and_ringbuffer
// writes FIN before the swimlane record, so FIN alone does not prove the tail
// record has drained. `reg_task_id` is that boundary dispatch's token, stored
// as the ACK gate.
//
// total_record_count accounting also lives here: one AICore record == one
// dispatch, so the dispatch count IS the AICore-side total. Bumping here
// (instead of inside complete_task) means level=1 (TASK_TIMING-only) gets
// accurate reconcile counts even when complete_task is bypassed.
void chip_swimlane_aicpu_on_aicore_dispatch(int core_id, int thread_idx, uint32_t reg_task_id) {
    if (!g_enable_chip_swimlane) {
        return;
    }
    if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
        return;
    }
    ChipSwimlaneAicoreTaskPool *ac_state = s_aicore_task_pools[core_id];
    if (ac_state == nullptr) {
        return;
    }
    uint32_t prev = s_aicore_dispatched_count[core_id];
    // Rotate exactly on the first dispatch of each non-initial BUFFER_SIZE
    // batch (prev = BUFFER_SIZE, 2*BUFFER_SIZE, ...). PLATFORM_AICORE_BUFFER_SIZE
    // is asserted power-of-two so the mod lowers to a bitwise AND.
    if (prev > 0 && (prev & (PLATFORM_AICORE_BUFFER_SIZE - 1)) == 0) {
        aicore_rotate(core_id, thread_idx, reg_task_id);
    }
    s_aicore_dispatched_count[core_id] = prev + 1;
    chip_swimlane_add_saturating(ac_state->head.total_record_count, 1);
    if (ac_state->head.current_buf_ptr == 0) {
        // No buffer to land in, so this dispatch produces no record: AICore
        // resolves the head lazily and gets a null buffer, and its reserve
        // refuses. Charging it to `live` instead would attribute it to whichever
        // buffer the pool hands over next — a buffer that never received it —
        // and the flush would then mark that buffer with a count it cannot back.
        chip_swimlane_add_saturating(ac_state->head.dropped_record_count, 1);
    } else {
        ac_state->head.live_record_count += 1;
    }
}

void chip_swimlane_aicpu_on_aicore_ack(int core_id, int thread_idx, uint32_t reg_task_id) {
    if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
        return;
    }
    AicorePendingEnqueue &pe = s_aicore_pending_enqueue[core_id];
    // Fast path: nothing stashed, or this is not the gating ACK/FIN. gate_reg_task_id
    // is the boundary dispatch's token; the first COND event carrying it means
    // AICore reached at least ACK of the new buffer's first task, hence passed
    // record_task + dsb of the old buffer's last record. reg_task_id is unique
    // per BUFFER_SIZE window, so this cannot fire early.
    if (pe.buf_ptr == 0 || pe.gate_reg_task_id != reg_task_id) {
        return;
    }
    publish_aicore_pending_buffer(core_id, thread_idx);
}

template <typename Buffer, typename Pool>
static Buffer *reserve_staged_record(
    Pool *pool, int thread_idx, uint32_t index, ChipSwimlaneBufferKind kind, uint32_t capacity, Buffer **cached
) {
    if (pool == nullptr || s_chip_swimlane_header == nullptr) return nullptr;
    auto *buffer = reinterpret_cast<Buffer *>(pool->head.current_buf_ptr);
    if (buffer != nullptr && buffer->count >= capacity) {
        const uint32_t tail = s_chip_swimlane_header->queue_tails[thread_idx];
        const uint32_t next = (tail + 1) % PLATFORM_PROF_READYQUEUE_SIZE;
        if (next == s_chip_swimlane_header->queue_heads[thread_idx]) return nullptr;
        rmb();
        const uint32_t count = buffer->count;
        auto context = l2_buffer_context<Buffer>(thread_idx, index, kind, cached);
        ChipSwimlaneDeviceModule<Buffer>::write_ready_entry(
            context, tail, pool->head.current_buf_ptr, pool->head.current_buf_seq, count
        );
        wmb();
        s_chip_swimlane_header->queue_tails[thread_idx] = next;
        chip_swimlane_add_saturating(pool->head.published_record_count, count);
        chip_swimlane_add_saturating(pool->head.published_buffer_count, 1);
        pool->head.current_buf_ptr = 0;
        ++pool->head.current_buf_seq;
        pool->head.live_record_count = 0;
        if (cached != nullptr) *cached = nullptr;
        buffer = nullptr;
    }
    if (buffer == nullptr) {
        const uint32_t head = pool->free_queue.head;
        if (head == pool->free_queue.tail) return nullptr;
        rmb();
        const uint64_t address = pool->free_queue.buffer_ptrs[head % PLATFORM_PROF_SLOT_COUNT];
        pool->free_queue.head = head + 1;
        if (address == 0) return nullptr;
        buffer = reinterpret_cast<Buffer *>(address);
        buffer->count = 0;
        buffer->recording_key = chip_swimlane_buffer_routing_key();
        buffer->execution_sequence = simpler::dfx::device_execution::sequence();
        buffer->local_seq = pool->head.current_buf_seq;
        wmb();
        pool->head.current_buf_ptr = address;
        if (cached != nullptr) *cached = buffer;
    }
    return buffer;
}

static void flush_staged_task_pair(int core_id, int thread_idx) {
    auto *core = s_aicore_task_pools[core_id];
    auto *timing = g_chip_swimlane_level >= ChipSwimlaneLevel::SCHEDULE_TIMING ? s_aicpu_task_pools[core_id] : nullptr;
    if (core == nullptr) return;
    auto *a = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(core->head.current_buf_ptr);
    auto *b =
        timing == nullptr ? nullptr : reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(timing->head.current_buf_ptr);
    const uint32_t ac = a == nullptr ? 0 : a->count;
    const uint32_t bc = b == nullptr ? 0 : b->count;
    if (ac == 0 && bc == 0) return;
    const uint32_t tail = s_chip_swimlane_header->queue_tails[thread_idx];
    const uint32_t head = s_chip_swimlane_header->queue_heads[thread_idx];
    const uint32_t needed = timing == nullptr ? 1U : 2U;
    const uint32_t free = (head + PLATFORM_PROF_READYQUEUE_SIZE - tail - 1) % PLATFORM_PROF_READYQUEUE_SIZE;
    const bool publish = ac != 0 && (timing == nullptr || ac == bc) && free >= needed;
    if (publish) {
        auto context = l2_buffer_context<ChipSwimlaneAicoreTaskBuffer>(
            thread_idx, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicoreTask, nullptr
        );
        ChipSwimlaneDeviceModule<ChipSwimlaneAicoreTaskBuffer>::write_ready_entry(
            context, tail, core->head.current_buf_ptr, core->head.current_buf_seq, ac
        );
        if (timing != nullptr) {
            auto other = l2_task_context(
                thread_idx, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicpuTask,
                &s_current_aicpu_task_buffers[core_id]
            );
            ChipSwimlaneTaskDeviceModule::write_ready_entry(
                other, (tail + 1) % PLATFORM_PROF_READYQUEUE_SIZE, timing->head.current_buf_ptr,
                timing->head.current_buf_seq, bc
            );
        }
        // This queue has one settlement writer; a consumer can only add room.
        wmb();
        s_chip_swimlane_header->queue_tails[thread_idx] = (tail + needed) % PLATFORM_PROF_READYQUEUE_SIZE;
        chip_swimlane_add_saturating(core->head.published_record_count, ac);
        chip_swimlane_add_saturating(core->head.published_buffer_count, 1);
        core->head.current_buf_ptr = 0;
        ++core->head.current_buf_seq;
        if (timing != nullptr) {
            chip_swimlane_add_saturating(timing->head.published_record_count, bc);
            chip_swimlane_add_saturating(timing->head.published_buffer_count, 1);
            timing->head.current_buf_ptr = 0;
            ++timing->head.current_buf_seq;
            s_current_aicpu_task_buffers[core_id] = nullptr;
        }
    } else {
        chip_swimlane_add_saturating(core->head.dropped_record_count, ac);
        if (a != nullptr) a->count = 0;
        if (timing != nullptr) {
            chip_swimlane_add_saturating(timing->head.dropped_record_count, bc);
            if (b != nullptr) b->count = 0;
        }
    }
    core->head.live_record_count = 0;
    wmb();
}

bool chip_swimlane_aicpu_record_staged_task(
    int core_id, int thread_idx, const ChipSwimlaneAicoreTaskRecord &record, uint64_t dispatch_time,
    uint64_t finish_time
) {
    if (!g_enable_chip_swimlane || core_id < 0 || core_id >= PLATFORM_MAX_CORES || thread_idx < 0 ||
        thread_idx >= PLATFORM_MAX_AICPU_THREADS)
        return false;
    auto *pool = s_aicore_task_pools[core_id];
    if (pool == nullptr) return false;
    auto *active = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(pool->head.current_buf_ptr);
    auto *timing_pool =
        g_chip_swimlane_level >= ChipSwimlaneLevel::SCHEDULE_TIMING ? s_aicpu_task_pools[core_id] : nullptr;
    auto *active_timing = timing_pool == nullptr ?
                              nullptr :
                              reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(timing_pool->head.current_buf_ptr);
    if ((active != nullptr && active->count >= PLATFORM_AICORE_BUFFER_SIZE) ||
        (active_timing != nullptr && active_timing->count >= PLATFORM_PROF_BUFFER_SIZE))
        flush_staged_task_pair(core_id, thread_idx);
    chip_swimlane_add_saturating(pool->head.total_record_count, 1);
    auto *buffer = reserve_staged_record<ChipSwimlaneAicoreTaskBuffer>(
        pool, thread_idx, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicoreTask,
        PLATFORM_AICORE_BUFFER_SIZE, nullptr
    );
    if (buffer == nullptr) {
        chip_swimlane_add_saturating(pool->head.dropped_record_count, 1);
        return false;
    }
    if (g_chip_swimlane_level >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
        auto *timing_pool = s_aicpu_task_pools[core_id];
        if (timing_pool == nullptr) {
            chip_swimlane_add_saturating(pool->head.dropped_record_count, 1);
            return false;
        }
        chip_swimlane_add_saturating(timing_pool->head.total_record_count, 1);
        auto *timing = reserve_staged_record<ChipSwimlaneAicpuTaskBuffer>(
            timing_pool, thread_idx, static_cast<uint32_t>(core_id), ChipSwimlaneBufferKind::AicpuTask,
            PLATFORM_PROF_BUFFER_SIZE, &s_current_aicpu_task_buffers[core_id]
        );
        if (timing == nullptr) {
            chip_swimlane_add_saturating(timing_pool->head.dropped_record_count, 1);
            chip_swimlane_add_saturating(pool->head.dropped_record_count, 1);
            return false;
        }
        auto &row = timing->records[timing->count++];
        row.reg_task_id = record.reg_task_id;
        row.dispatch_time = dispatch_time;
        row.finish_time = finish_time;
    }
    buffer->records[buffer->count++] = record;
    pool->head.live_record_count = buffer->count;
    // L2 readers acquire the paired ready entries. Their queue-tail publication orders both buffers.
    if (g_chip_swimlane_level != ChipSwimlaneLevel::SCHEDULE_TIMING) wmb();
    return true;
}

int chip_swimlane_aicpu_complete_task(
    int core_id, int thread_idx, uint32_t reg_task_id, uint64_t dispatch_time, uint64_t finish_time
) {
    if (core_id < 0 || core_id >= PLATFORM_MAX_CORES) {
        return -1;
    }
    ChipSwimlaneAicpuTaskPool *state = s_aicpu_task_pools[core_id];
    if (state == nullptr) {
        return -1;
    }

    // Account every commit attempt up front so host can detect silent loss as
    // `device_total - (collected + dropped)`.
    chip_swimlane_add_saturating(state->head.total_record_count, 1);

    ChipSwimlaneAicpuTaskBuffer *chip_swimlane_buf = s_current_aicpu_task_buffers[core_id];
    if (chip_swimlane_buf == nullptr) {
        chip_swimlane_buf = try_pop_records_buffer(core_id, state, state->head.current_buf_seq);
        if (chip_swimlane_buf == nullptr) {
            // No active records buffer (init ran out of free buffers or host has
            // not refilled after the last published full buffer); count as drop
            // so host reconciliation stays consistent.
            chip_swimlane_add_saturating(state->head.dropped_record_count, 1);
            return -1;
        }
    }
    uint32_t count = chip_swimlane_buf->count;
    if (count >= PLATFORM_PROF_BUFFER_SIZE) {
        // Defensive: should not happen because we rotate at end of every commit.
        chip_swimlane_add_saturating(state->head.dropped_record_count, 1);
        return -1;
    }

    // AICPU-only timing — three fields, two cache half-lines. Identity
    // (task_token, core_type) lives in the AICore record; the host
    // joins by reg_task_id. See ChipSwimlaneAicpuTaskRecord header comment.
    ChipSwimlaneAicpuTaskRecord *record = &chip_swimlane_buf->records[count];
    record->reg_task_id = reg_task_id;
    record->dispatch_time = dispatch_time;
    record->finish_time = finish_time;

    uint32_t new_count = count + 1;
    chip_swimlane_buf->count = new_count;

    // Rotate AICpu's ChipSwimlaneAicpuTaskBuffer after the write so the just-committed
    // record is preserved.
    if (new_count >= PLATFORM_PROF_BUFFER_SIZE) {
        switch_task_buffer(core_id, thread_idx);
    }

    // AICore-pool stats (total_record_count) are bumped on the dispatch side,
    // not here. See chip_swimlane_aicpu_on_aicore_dispatch — counting per
    // dispatch keeps reconcile counts accurate even at level=1 where this
    // function never runs.
    return 0;
}

void chip_swimlane_aicpu_flush(int thread_idx, const int *cur_thread_cores, int core_num) {
    if (!g_enable_chip_swimlane) {
        return;
    }

    void *chip_swimlane_base = reinterpret_cast<void *>(g_platform_chip_swimlane_base);
    if (chip_swimlane_base == nullptr) {
        return;
    }

    rmb();

    LOG_INFO("Thread %d: Flushing performance buffers for %d cores", thread_idx, core_num);

    int flushed_count = 0;

    for (int i = 0; i < core_num; i++) {
        int core_id = cur_thread_cores[i];
        ChipSwimlaneAicpuTaskPool *state = s_aicpu_task_pools[core_id];
        if (state == nullptr) continue;

        rmb();
        uint64_t buf_ptr = state->head.current_buf_ptr;
        if (buf_ptr == 0) {
            // No active buffer
        } else {
            ChipSwimlaneAicpuTaskBuffer *buf = reinterpret_cast<ChipSwimlaneAicpuTaskBuffer *>(buf_ptr);
            if (buf->count > 0) {
                uint32_t seq = state->head.current_buf_seq;
                // Read before publication: a successful commit hands the
                // buffer to the host, which may recycle it before this
                // function's next statement runs.
                const uint32_t saved_count = buf->count;
                int rc = enqueue_ready_buffer(
                    s_chip_swimlane_header, thread_idx, core_id, buf_ptr, seq, saved_count,
                    ChipSwimlaneBufferKind::AicpuTask
                );
                if (rc == 0) {
                    LOG_INFO("Thread %d: Core %d flushed buffer with %u records", thread_idx, core_id, saved_count);
                    chip_swimlane_add_saturating(state->head.published_record_count, saved_count);
                    chip_swimlane_add_saturating(state->head.published_buffer_count, 1);
                    flushed_count++;
                    state->head.current_buf_ptr = 0;
                    s_current_aicpu_task_buffers[core_id] = nullptr;
                    wmb();
                } else {
                    // ready_queue full at end-of-run: account the loss, but
                    // keep the buffer. Clearing the pointer here used to strand
                    // it — the host never saw it, so nothing returned it to the
                    // free queue. Retaining it lets the next run's init reuse
                    // it in place, which is the only return available to AICPU.
                    LOG_ERROR(
                        "Thread %d: Core %d failed to enqueue buffer (queue full), %u records lost!", thread_idx,
                        core_id, saved_count
                    );
                    chip_swimlane_add_saturating(state->head.dropped_record_count, saved_count);
                    buf->count = 0;
                    wmb();
                }
            }
        }

        // Also flush the current AICore buffer to the ready queue so the host
        // sees this run's final batch of AICore timestamps.
        ChipSwimlaneAicoreTaskPool *ac_state = s_aicore_task_pools[core_id];
        if (ac_state == nullptr) continue;

        // Drain any ACK-gated buffer still stashed from a rotation whose gate
        // ACK was never observed before teardown. By run end every AICore task
        // has completed, so the buffer's records are fully drained. Enqueue it
        // before the current buffer so ready-queue order follows buffer_seq.
        publish_aicore_pending_buffer(core_id, thread_idx);

        if (s_self_scheduled_cores) observe_self_scheduled_count(ac_state);
        rmb();
        uint64_t ac_buf_ptr = ac_state->head.current_buf_ptr;
        if (ac_buf_ptr == 0) continue;

        // How many records the current buffer holds, tracked per dispatch rather
        // than derived. `live_record_count` is bumped in
        // chip_swimlane_aicpu_on_aicore_dispatch, so it is accurate at every
        // level — including TASK_TIMING, where complete_task is bypassed.
        //
        // Stamping the real count is load-bearing on the failure path below,
        // which charges `dropped` by exactly this many records: an over-stated
        // mark inflates `dropped` and breaks the accounting identity.
        if (ac_state->head.live_record_count == 0) {
            // Nothing to publish. The buffer stays this pool's, for the next
            // run's init to reuse — see the retention rule there.
            continue;
        }
        uint32_t ac_mark = take_aicore_live_count(ac_state);
        ChipSwimlaneAicoreTaskBuffer *ac_buf = reinterpret_cast<ChipSwimlaneAicoreTaskBuffer *>(ac_buf_ptr);
        ac_buf->count = ac_mark;
        wmb();

        uint32_t ac_seq = ac_state->head.current_buf_seq;
        int rc = enqueue_ready_buffer(
            s_chip_swimlane_header, thread_idx, core_id, ac_buf_ptr, ac_seq, ac_mark, ChipSwimlaneBufferKind::AicoreTask
        );
        if (rc == 0) {
            LOG_INFO(
                "Thread %d: Core %d flushed AICore buffer (seq=%u, count=%u)", thread_idx, core_id, ac_seq, ac_mark
            );
            chip_swimlane_add_saturating(ac_state->head.published_record_count, ac_mark);
            chip_swimlane_add_saturating(ac_state->head.published_buffer_count, 1);
            ac_state->head.current_buf_ptr = 0;
            wmb();
        } else {
            // Same retention rule as the task pool: the buffer stays this
            // pool's so the next run's init can reuse it, since a cleared
            // pointer would strand storage the host never received.
            LOG_ERROR("Thread %d: Core %d failed to enqueue AICore buffer at flush (queue full)", thread_idx, core_id);
            chip_swimlane_add_saturating(ac_state->head.dropped_record_count, ac_mark);
            wmb();
        }
    }

    wmb();

    // Terminal snapshots for every core this thread owns, including cores whose
    // pools stayed idle: an enabled producer that closes with zeros is
    // distinguishable from one that never reported. Deliberately a second pass,
    // after the loop above has settled every counter it can change.
    for (int i = 0; i < core_num; i++) {
        const int core_id = cur_thread_cores[i];
        const ChipSwimlaneAicpuTaskPool *task_state = s_aicpu_task_pools[core_id];
        if (task_state != nullptr) {
            close_run_terminal(PLATFORM_RUN_TERMINAL_AICPU_TASK_BASE + core_id, &task_state->head);
        }
        const ChipSwimlaneAicoreTaskPool *ac_state = s_aicore_task_pools[core_id];
        if (ac_state != nullptr) {
            close_run_terminal(PLATFORM_RUN_TERMINAL_AICORE_TASK_BASE + core_id, &ac_state->head);
        }
    }

    LOG_INFO("Thread %d: Performance buffer flush complete, %d buffers flushed", thread_idx, flushed_count);
}

// Make a pool's current active buffer available to this run: adopt the one a
// previous run's final drain left on the head, or pop the first free_queue
// entry. Uses the same engine path as subsequent phase rotations.
//
// Same retention rule the task and AICore pools follow in
// chip_swimlane_aicpu_init(): only a successful enqueue releases a buffer, so a
// pointer still set here is one the previous run could not hand over — it had
// nothing to publish, or its enqueue failed. AICPU is the free queue's consumer
// and never its producer, so popping a replacement would strand that buffer;
// reusing it in place is the return, and re-stamping is what makes the reuse
// safe.
//
// Unlike those two pools this one does not zero a non-empty retained buffer:
// the phase flush already resets `count` when it charges `dropped`, so a
// non-zero count here is an unaccounted lifecycle rather than a charged one.
template <typename Buffer>
static Buffer *prime_phase_pool(
    ChipSwimlaneAicpuTaskPool *state, int thread_idx, ChipSwimlaneBufferKind kind, Buffer **current_buf_out,
    const char *kind_label
) {
    using Module = ChipSwimlaneDeviceModule<Buffer>;
    using Engine = profiling_device::DeviceProfilerEngine<Module>;
    if (state == nullptr) return nullptr;
    auto ctx = l2_buffer_context(thread_idx, 0, kind, current_buf_out);

    rmb();
    auto *retained = reinterpret_cast<Buffer *>(state->head.current_buf_ptr);
    if (retained != nullptr && Module::count(retained) == 0) {
        // claim_free()'s publication order without the free-queue head advance:
        // the sequence this run numbers from, then the run identity through the
        // same hook the pop path stamps with, then one barrier so both are
        // visible before the first record and before any enqueue_ready().
        // `count` is already zero, established with a barrier by whichever path
        // left the buffer here.
        Module::set_current_seq(state, 0);
        Module::on_pop_success(ctx, state, retained);
        wmb();
        LOG_DEBUG(
            "Thread %d: adopted retained %s phase buffer (addr=0x%lx)", thread_idx, kind_label,
            reinterpret_cast<uint64_t>(retained)
        );
        return retained;
    }
    if (retained != nullptr) {
        // Records on a retained head were neither handed to the host nor
        // charged to `dropped`; the host reconcile reports them against the run
        // that wrote them. They stay as they are — this run neither publishes
        // nor re-stamps them — and the pop below replaces the head that owns
        // them, so the buffer itself is not recovered.
        LOG_ERROR(
            "Thread %d: %s phase head still holds %u unflushed records, not reusing it", thread_idx, kind_label,
            Module::count(retained)
        );
    }

    Buffer *buf = Engine::try_pop_free(ctx, state, /*next_seq=*/0);
    if (buf == nullptr) {
        LOG_ERROR("Thread %d: %s phase free_queue is empty during init!", thread_idx, kind_label);
        if (current_buf_out != nullptr) {
            *current_buf_out = nullptr;
        }
        // The head is left as it is: either already clear, or still the only
        // reference to the buffer this run refused to reuse.
        return nullptr;
    }

    LOG_DEBUG(
        "Thread %d: popped initial %s phase buffer (addr=0x%lx)", thread_idx, kind_label,
        reinterpret_cast<uint64_t>(buf)
    );
    return buf;
}

void chip_swimlane_aicpu_init_phase(int /*worker_count*/, int num_sched_phase_threads, int num_orch_phase_threads) {
    void *chip_swimlane_base = reinterpret_cast<void *>(g_platform_chip_swimlane_base);
    if (chip_swimlane_base == nullptr) {
        LOG_ERROR("chip_swimlane_data_base is NULL, cannot initialize phase profiling");
        return;
    }

    s_chip_swimlane_header = get_chip_swimlane_header(chip_swimlane_base);

    s_chip_swimlane_header->num_sched_phase_threads = static_cast<uint32_t>(num_sched_phase_threads);
    s_chip_swimlane_header->num_orch_phase_threads = static_cast<uint32_t>(num_orch_phase_threads);
    s_chip_swimlane_header->num_phase_cores = 0;
    memset(s_chip_swimlane_header->core_to_thread, -1, sizeof(s_chip_swimlane_header->core_to_thread));
    s_phase_initialized = true;

    int sched_n = num_sched_phase_threads;
    if (sched_n > PLATFORM_MAX_AICPU_THREADS) sched_n = PLATFORM_MAX_AICPU_THREADS;
    int orch_n = num_orch_phase_threads;
    if (orch_n > PLATFORM_MAX_AICPU_THREADS) orch_n = PLATFORM_MAX_AICPU_THREADS;

    for (int t = 0; t < sched_n; t++) {
        auto *state = get_sched_phase_buffer_state(chip_swimlane_base, t);
        s_sched_phase_pools[t] = state;
        s_current_sched_phase_buffers[t] = prime_phase_pool<ChipSwimlaneAicpuSchedPhaseBuffer>(
            state, t, ChipSwimlaneBufferKind::AicpuSchedPhase, &s_current_sched_phase_buffers[t], "sched"
        );
    }
    for (int t = sched_n; t < PLATFORM_MAX_AICPU_THREADS; t++) {
        s_sched_phase_pools[t] = nullptr;
        s_current_sched_phase_buffers[t] = nullptr;
    }

    for (int t = 0; t < orch_n; t++) {
        auto *state = get_orch_phase_buffer_state(chip_swimlane_base, t);
        s_orch_phase_pools[t] = state;
        s_current_orch_phase_buffers[t] = prime_phase_pool<ChipSwimlaneAicpuOrchPhaseBuffer>(
            state, t, ChipSwimlaneBufferKind::AicpuOrchPhase, &s_current_orch_phase_buffers[t], "orch"
        );
    }
    for (int t = orch_n; t < PLATFORM_MAX_AICPU_THREADS; t++) {
        s_orch_phase_pools[t] = nullptr;
        s_current_orch_phase_buffers[t] = nullptr;
    }

    wmb();

    LOG_INFO(
        "Phase profiling initialized: %d sched threads, %d orch threads, %d records/thread", num_sched_phase_threads,
        num_orch_phase_threads, PLATFORM_PHASE_RECORDS_PER_THREAD
    );
}

// Generic phase-buffer switch. Enqueue the full buffer to its thread's
// ready queue under `kind`, then pop a fresh buffer from free_queue. Sets
// `*current_buf_out` to nullptr if no free buffer is available — subsequent
// records on that thread will drop until the host catches up.
// `thread_idx` is the AICPU thread doing the enqueue (always the caller); it
// selects that thread's own SPSC ready queue, which it must own exclusively.
// `pool_idx` is the pool ordinal the host uses to file records and recycle the
// buffer to that pool (the same ordinal indexes the output lane). For sched
// pools the two coincide (thread t → queue t, pool t); for the single orch
// instance they differ (orchestrator's thread, but pool ordinal 0).
template <typename Buffer>
static void switch_phase_buffer(
    int thread_idx, uint32_t pool_idx, ChipSwimlaneAicpuTaskPool *state, Buffer **current_buf_out,
    ChipSwimlaneBufferKind kind, const char *kind_label
) {
    Buffer *full_buf = *current_buf_out;
    if (state == nullptr || full_buf == nullptr) return;

    LOG_INFO("Thread %d: %s phase buffer is full (count=%u)", thread_idx, kind_label, full_buf->count);

    auto ctx = l2_buffer_context(thread_idx, pool_idx, kind, current_buf_out);
    profiling_device::DeviceProfilerEngine<ChipSwimlaneDeviceModule<Buffer>>::switch_buffer(ctx, state);
}

// Acquire a writable slot in the per-thread phase buffer. Handles the
// nullptr-recover path (a prior switch couldn't pop a free buffer) and the
// buffer-full → switch path. Returns nullptr if the record must be dropped;
// callers should bump `dropped_record_count` and return when nullptr.
template <typename Buffer, typename Record>
static Record *acquire_phase_slot(
    int thread_idx, uint32_t pool_idx, ChipSwimlaneAicpuTaskPool *state, Buffer **current_buf_out,
    ChipSwimlaneBufferKind kind, const char *kind_label
) {
    Buffer *buf = *current_buf_out;
    if (buf == nullptr) {
        auto ctx = l2_buffer_context(thread_idx, pool_idx, kind, current_buf_out);
        buf = profiling_device::DeviceProfilerEngine<ChipSwimlaneDeviceModule<Buffer>>::pop_free(
            ctx, state, state->head.current_buf_seq
        );
        if (buf != nullptr) {
            LOG_INFO("Thread %d: recovered %s phase buffer", thread_idx, kind_label);
        }
        if (buf == nullptr) return nullptr;
    }

    uint32_t idx = buf->count;
    if (idx >= PLATFORM_PHASE_RECORDS_PER_THREAD) {
        switch_phase_buffer(thread_idx, pool_idx, state, current_buf_out, kind, kind_label);
        buf = *current_buf_out;
        if (buf == nullptr) return nullptr;
        idx = buf->count;
        if (idx >= PLATFORM_PHASE_RECORDS_PER_THREAD) return nullptr;
    }
    Record *record = &buf->records[idx];
    buf->count = idx + 1;
    return record;
}

static inline ChipSwimlaneAicpuSchedPhaseRecord *acquire_sched_phase_record(int thread_idx) {
    if (!s_phase_initialized) return nullptr;
    auto *state = s_sched_phase_pools[thread_idx];
    if (state == nullptr) return nullptr;

    chip_swimlane_add_saturating(state->head.total_record_count, 1);

    auto *record = acquire_phase_slot<ChipSwimlaneAicpuSchedPhaseBuffer, ChipSwimlaneAicpuSchedPhaseRecord>(
        /*thread_idx=*/thread_idx, /*pool_idx=*/static_cast<uint32_t>(thread_idx), state,
        &s_current_sched_phase_buffers[thread_idx], ChipSwimlaneBufferKind::AicpuSchedPhase, "sched"
    );
    if (record == nullptr) {
        chip_swimlane_add_saturating(state->head.dropped_record_count, 1);
        return nullptr;
    }
    return record;
}

static inline void fill_sched_phase_record(
    ChipSwimlaneAicpuSchedPhaseRecord *record, SchedPhaseKind kind, uint64_t start_time, uint64_t end_time,
    uint32_t loop_iter, uint32_t tasks_processed, const int16_t *shared_at_start, const int16_t *shared_at_end
) {
    record->start_time = start_time;
    record->end_time = end_time;
    record->loop_iter = loop_iter;
    record->kind = kind;
    record->participant_kind = SchedPhaseParticipantKind::Aicpu;
    record->participant_has_task = 0;
    record->participant_worker_id = 0;
    record->participant_physical_core_id = UINT32_MAX;
    record->tasks_processed = tasks_processed;
    auto copy_snapshot = [](int16_t dst[CHIP_SWIMLANE_NUM_QUEUE_SHAPES], const int16_t *src) {
        if (src == nullptr) {
            for (int i = 0; i < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; i++)
                dst[i] = 0;
        } else {
            for (int i = 0; i < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; i++)
                dst[i] = src[i];
        }
    };
    copy_snapshot(record->shared_depth_at_start, shared_at_start);
    copy_snapshot(record->shared_depth_at_end, shared_at_end);
}

void chip_swimlane_aicpu_record_sched_phase(
    int thread_idx, SchedPhaseKind kind, uint64_t start_time, uint64_t end_time, uint32_t loop_iter,
    uint32_t tasks_processed, uint32_t pop_hit, uint32_t pop_miss, const int16_t *shared_at_start,
    const int16_t *shared_at_end
) {
    auto *record = acquire_sched_phase_record(thread_idx);
    if (record == nullptr) return;
    fill_sched_phase_record(
        record, kind, start_time, end_time, loop_iter, tasks_processed, shared_at_start, shared_at_end
    );
    record->participant_worker_id = static_cast<uint32_t>(thread_idx);
    record->phase_data.dispatch.pop_hit = pop_hit;
    record->phase_data.dispatch.pop_miss = pop_miss;
}

void chip_swimlane_aicpu_record_task_phase(
    int thread_idx, SchedPhaseKind kind, uint64_t start_time, uint64_t end_time, uint32_t loop_iter, TaskId task_id,
    uint32_t tasks_processed
) {
    auto *record = acquire_sched_phase_record(thread_idx);
    if (record == nullptr) return;
    fill_sched_phase_record(
        record, kind, start_time, end_time, loop_iter, tasks_processed, /*shared_at_start=*/nullptr,
        /*shared_at_end=*/nullptr
    );
    record->participant_worker_id = static_cast<uint32_t>(thread_idx);
    record->phase_data.task_id = task_id;
}

void chip_swimlane_aicpu_record_staged_phase(int transport_thread, const ChipSwimlaneAicpuSchedPhaseRecord &source) {
    if (!s_phase_initialized || transport_thread < 0 || transport_thread >= PLATFORM_MAX_AICPU_THREADS) return;
    auto *pool = s_sched_phase_pools[transport_thread];
    if (pool == nullptr) return;
    chip_swimlane_add_saturating(pool->head.total_record_count, 1);
    auto *buffer = reserve_staged_record<ChipSwimlaneAicpuSchedPhaseBuffer>(
        pool, transport_thread, static_cast<uint32_t>(transport_thread), ChipSwimlaneBufferKind::AicpuSchedPhase,
        PLATFORM_PHASE_RECORDS_PER_THREAD, &s_current_sched_phase_buffers[transport_thread]
    );
    if (buffer == nullptr) {
        chip_swimlane_add_saturating(pool->head.dropped_record_count, 1);
        return;
    }
    buffer->records[buffer->count++] = source;
}

void chip_swimlane_aicpu_set_orch_thread_idx(int thread_idx) { s_orch_thread_idx = thread_idx; }

void chip_swimlane_aicpu_record_orch_phase(
    uint64_t start_time, uint64_t end_time, TaskId task_id, uint32_t submit_idx
) {
    if (s_orch_thread_idx < 0 || !s_phase_initialized) return;
    // Single orch instance (dep_gen / scope_stats style): all orch records
    // funnel into pool ordinal 0, regardless of which AICPU thread the
    // orchestrator runs on. s_orch_thread_idx is the orchestrator's AICPU
    // thread index — used only to pick its own ready queue (SPSC owner); the
    // entry is tagged with pool ordinal 0 so the host files it into orch lane 0.
    auto *state = s_orch_phase_pools[0];
    if (state == nullptr) return;

    chip_swimlane_add_saturating(state->head.total_record_count, 1);

    auto *record = acquire_phase_slot<ChipSwimlaneAicpuOrchPhaseBuffer, ChipSwimlaneAicpuOrchPhaseRecord>(
        /*thread_idx=*/s_orch_thread_idx, /*pool_idx=*/0, state, &s_current_orch_phase_buffers[0],
        ChipSwimlaneBufferKind::AicpuOrchPhase, "orch"
    );
    if (record == nullptr) {
        chip_swimlane_add_saturating(state->head.dropped_record_count, 1);
        return;
    }
    record->start_time = start_time;
    record->end_time = end_time;
    record->task_id = task_id;
    record->submit_idx = submit_idx;
}

// Final-drain flush of one phase pool's active buffer. `thread_idx` / `pool_idx`
// as in switch_phase_buffer.
//
// The head is cleared only when the host took the buffer. A failed enqueue
// keeps it on the head with `count` reset — the same ownership rule
// switch_buffer() follows for in-run rotation — so the buffer stays reachable
// through the head and prime_phase_pool() adopts it for the next run. Clearing
// it on that branch would leave it in neither the head nor the free_queue.
static void flush_phase_pool(
    int thread_idx, uint32_t pool_idx, ChipSwimlaneAicpuTaskPool *state, ChipSwimlaneBufferKind kind,
    const char *kind_label
) {
    if (state == nullptr) return;
    rmb();
    uint64_t buf_ptr = state->head.current_buf_ptr;
    if (buf_ptr == 0) return;
    // `count` sits AFTER the records[] array in TypedBuffer, so its byte offset
    // is N * sizeof(Record) — different for sched (40B) vs orch (32B) records.
    // Read/write it through the matching buffer type; a single fixed cast reads
    // past the orch buffer, sees 0, and silently skips the orch flush.
    volatile uint32_t *count_ptr = (kind == ChipSwimlaneBufferKind::AicpuOrchPhase) ?
                                       &reinterpret_cast<ChipSwimlaneAicpuOrchPhaseBuffer *>(buf_ptr)->count :
                                       &reinterpret_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(buf_ptr)->count;
    if (*count_ptr == 0) return;
    uint32_t seq = state->head.current_buf_seq;
    // Read before publication: a successful commit hands the buffer to the
    // host, which may recycle it before the next statement here runs.
    const uint32_t saved_count = *count_ptr;
    int rc = enqueue_ready_buffer(s_chip_swimlane_header, thread_idx, pool_idx, buf_ptr, seq, saved_count, kind);
    if (rc == 0) {
        LOG_INFO("Thread %d: flushed %s phase buffer with %u records", thread_idx, kind_label, saved_count);
        chip_swimlane_add_saturating(state->head.published_record_count, saved_count);
        chip_swimlane_add_saturating(state->head.published_buffer_count, 1);
        state->head.current_buf_ptr = 0;
    } else {
        LOG_ERROR(
            "Thread %d: failed to enqueue %s phase buffer (queue full), %u records lost!", thread_idx, kind_label,
            saved_count
        );
        chip_swimlane_add_saturating(state->head.dropped_record_count, saved_count);
        *count_ptr = 0;
    }
    wmb();
}

// Final-drain flush of the scheduler-phase pool owned by this scheduler thread.
void chip_swimlane_aicpu_flush_sched_phase_buffer(int thread_idx) {
    if (!s_phase_initialized || s_chip_swimlane_header == nullptr) return;
    flush_phase_pool(
        thread_idx, static_cast<uint32_t>(thread_idx), s_sched_phase_pools[thread_idx],
        ChipSwimlaneBufferKind::AicpuSchedPhase, "sched"
    );
    s_current_sched_phase_buffers[thread_idx] = nullptr;
    // Here rather than inside flush_phase_pool, which returns early for a pool
    // with no active buffer or no records — an enabled-but-idle pool must still
    // close.
    if (s_sched_phase_pools[thread_idx] != nullptr) {
        close_run_terminal(PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE + thread_idx, &s_sched_phase_pools[thread_idx]->head);
    }
}

// Final-drain flush of the single orchestrator's orch-phase pool (ordinal 0).
// Called once by the orchestrator thread at orchestration end; see
// record_orch_phase for the pool-0 / own-ready-queue tagging.
void chip_swimlane_aicpu_flush_orch_phase_buffer(int thread_idx) {
    if (!s_phase_initialized || s_chip_swimlane_header == nullptr) return;
    flush_phase_pool(thread_idx, /*pool_idx=*/0, s_orch_phase_pools[0], ChipSwimlaneBufferKind::AicpuOrchPhase, "orch");
    s_current_orch_phase_buffers[0] = nullptr;
    // Single orchestrator instance, so the entry is pool 0's regardless of which
    // thread ran it.
    if (s_orch_phase_pools[0] != nullptr) {
        close_run_terminal(PLATFORM_RUN_TERMINAL_ORCH_PHASE_BASE + 0, &s_orch_phase_pools[0]->head);
    }
}

void chip_swimlane_aicpu_init_core_assignments(int total_cores) {
    if (!s_phase_initialized) {
        return;
    }
    memset(s_chip_swimlane_header->core_to_thread, -1, sizeof(s_chip_swimlane_header->core_to_thread));
    s_chip_swimlane_header->num_phase_cores = static_cast<uint32_t>(total_cores);
    wmb();
    LOG_INFO("Core-to-thread mapping init: %d cores", total_cores);
}

void chip_swimlane_aicpu_write_core_assignments_for_thread(int thread_idx, const int *core_ids, int core_num) {
    if (!s_phase_initialized) {
        return;
    }
    for (int i = 0; i < core_num; i++) {
        int core_id = core_ids[i];
        if (core_id >= 0 && core_id < PLATFORM_MAX_CORES) {
            s_chip_swimlane_header->core_to_thread[core_id] = static_cast<int8_t>(thread_idx);
        }
    }
    wmb();
}

void chip_swimlane_aicpu_flush_staged(int thread_idx, const int *core_ids, int core_count) {
    if (!g_enable_chip_swimlane || s_chip_swimlane_header == nullptr || thread_idx < 0 ||
        thread_idx >= PLATFORM_MAX_AICPU_THREADS)
        return;
    for (int i = 0; i < core_count; ++i) {
        const int core = core_ids[i];
        if (core < 0 || core >= PLATFORM_MAX_CORES) continue;
        flush_staged_task_pair(core, thread_idx);
        if (s_aicore_task_pools[core] != nullptr)
            close_run_terminal(PLATFORM_RUN_TERMINAL_AICORE_TASK_BASE + core, &s_aicore_task_pools[core]->head);
        if (s_aicpu_task_pools[core] != nullptr)
            close_run_terminal(PLATFORM_RUN_TERMINAL_AICPU_TASK_BASE + core, &s_aicpu_task_pools[core]->head);
    }
    if (!s_phase_initialized || g_chip_swimlane_level < ChipSwimlaneLevel::SCHED_PHASES) return;
    auto *pool = s_sched_phase_pools[thread_idx];
    if (pool == nullptr) return;
    auto *buffer = reinterpret_cast<ChipSwimlaneAicpuSchedPhaseBuffer *>(pool->head.current_buf_ptr);
    if (buffer != nullptr && buffer->count != 0) {
        const uint32_t count = buffer->count;
        const uint32_t tail = s_chip_swimlane_header->queue_tails[thread_idx];
        const uint32_t next = (tail + 1) % PLATFORM_PROF_READYQUEUE_SIZE;
        if (next != s_chip_swimlane_header->queue_heads[thread_idx]) {
            auto context = l2_buffer_context<ChipSwimlaneAicpuSchedPhaseBuffer>(
                thread_idx, static_cast<uint32_t>(thread_idx), ChipSwimlaneBufferKind::AicpuSchedPhase,
                &s_current_sched_phase_buffers[thread_idx]
            );
            ChipSwimlaneDeviceModule<ChipSwimlaneAicpuSchedPhaseBuffer>::write_ready_entry(
                context, tail, pool->head.current_buf_ptr, pool->head.current_buf_seq, count
            );
            wmb();
            s_chip_swimlane_header->queue_tails[thread_idx] = next;
            chip_swimlane_add_saturating(pool->head.published_record_count, count);
            chip_swimlane_add_saturating(pool->head.published_buffer_count, 1);
            pool->head.current_buf_ptr = 0;
            ++pool->head.current_buf_seq;
            s_current_sched_phase_buffers[thread_idx] = nullptr;
        } else {
            chip_swimlane_add_saturating(pool->head.dropped_record_count, count);
            buffer->count = 0;
        }
        wmb();
    }
    close_run_terminal(PLATFORM_RUN_TERMINAL_SCHED_PHASE_BASE + thread_idx, &pool->head);
}
