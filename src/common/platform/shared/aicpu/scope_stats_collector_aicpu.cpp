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

// Platform-layer scope_stats collector (streaming).
//
// Owns the scope depth/site stack and exposes pure-value APIs for runtime to
// report the task/heap ring start/end and tensormap usage at scope boundaries.
// One ScopeStatsRecord is appended per boundary (begin and end) into a pooled
// ScopeStatsBuffer; full buffers stream to the host via the per-thread
// ready_queue (SPSC, mirrors dep_gen). No runtime-specific types cross the
// boundary.

#include "aicpu/scope_stats_collector_aicpu.h"
#include <cstring>

#include "aicpu/dfx_execution_aicpu.h"
#include "aicpu/diagnostic_run_terminal_aicpu.h"
#include "aicpu/profiler_device_engine.h"
#include "common/diagnostic_run_terminal.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/scope_stats.h"
#include "common/unified_log.h"

// ---------------------------------------------------------------------------
// Collector state
// ---------------------------------------------------------------------------

int32_t scope_stats_depth = -1;
static bool scope_stats_enabled = false;

// Streaming transport state — single dep_gen-style instance (the orchestrator).
static ScopeStatsDataHeader *s_scope_stats_header = nullptr;
static ScopeStatsBufferState *s_scope_stats_state = nullptr;
static int s_orch_thread_idx = -1;  // set via scope_stats_aicpu_set_orch_thread_idx

// Where this run's producer accounting is published, and which bank of it is
// this run's. Zero means the host mapped none, which is the default path: the
// producer then keeps its counters and publishes nothing, exactly as before.
/**
 * This run's terminal bank — the address of its first producer entry — pushed
 * at kernel entry from the launching run's KernelArgs. 0 means the host
 * resolved none, which is every run with this collector's retention off, and
 * is what keeps the device off an address nobody mapped.
 */
static uint64_t s_run_terminal_bank = 0;

// Cumulative heap-ring wrap counts per ring, indexed by SCOPE_STATS_HEAP_SIDE_*.
// Fed by the runtime via scope_stats_note_heap_wrap at each wrap; used to unroll
// the boundary-sampled wrapping offsets into monotonic values (see
// unroll_heap_offset). Reset in set_platform_scope_stats_base.
static uint64_t s_heap_wraps[SCOPE_STATS_MAX_RING_DEPTH][2] = {};

static constexpr uint64_t kScopeStatsQueueBackpressureWaitCycles = PLATFORM_DFX_BACKPRESSURE_TIMEOUT_CYCLES;

namespace {

const char *s_pending_site_file = nullptr;
int32_t s_pending_site_line = 0;

const char *s_scope_site_file[SCOPE_STATS_MAX_SCOPE_DEPTH] = {};
int32_t s_scope_site_line[SCOPE_STATS_MAX_SCOPE_DEPTH] = {};
// Ring id of each open scope, recorded at scope_stats_begin. Lets a heap-wrap
// report (which carries no ring id) be attributed to the current scope's ring.
int s_scope_ring[SCOPE_STATS_MAX_SCOPE_DEPTH] = {};

inline const char *basename_of(const char *path) {
    if (!path) return "(unknown)";
    const char *base = path;
    for (const char *p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    return base;
}

inline void copy_basename(char (&dst)[32], const char *src) {
    // site_file is a compile-time-constant string pointer; the same scope source
    // line (e.g. a begin_scope inside an unroll loop) reuses the same pointer on
    // every iteration. Memoize the basename scan keyed by that pointer so a
    // repeated site becomes a single 32B copy instead of a full-path rescan.
    static const char *s_cached_src = nullptr;
    static char s_cached[32];
    if (src != nullptr && src == s_cached_src) {
        memcpy(dst, s_cached, sizeof(dst));
        return;
    }
    const char *base = basename_of(src);
    size_t i = 0;
    for (; i + 1 < sizeof(dst) && base[i]; i++)
        dst[i] = base[i];
    dst[i] = '\0';
    if (src != nullptr) {
        s_cached_src = src;
        memcpy(s_cached, dst, sizeof(dst));
    }
}

namespace {

/**
 * Saturating 32-bit accumulate.
 *
 * `UINT32_MAX` is the reserved "at or past the countable limit" value: the
 * host settles a run whose counter reads it as counts-unknown. Wrapping
 * instead would let a run that appended 2^32 records and dropped every one
 * report a balanced, empty, complete result.
 */
inline void saturating_add(volatile uint32_t &counter, uint32_t by) {
    const uint32_t current = counter;
    counter = (by >= UINT32_MAX - current) ? UINT32_MAX : current + by;
}

}  // namespace

struct ScopeStatsDeviceModule {
    struct Context {
        ScopeStatsDataHeader *header;
        int thread_idx;
    };

    using DataHeader = ScopeStatsDataHeader;
    using State = ScopeStatsBufferState;
    using FreeQueue = ScopeStatsFreeQueue;
    using Buffer = ScopeStatsBuffer;

    static constexpr uint32_t kReadyQueueSize = PLATFORM_SCOPE_STATS_READYQUEUE_SIZE;
    static constexpr uint32_t kSlotCount = PLATFORM_SCOPE_STATS_SLOT_COUNT;
    static constexpr uint64_t kBackpressureWaitCycles = kScopeStatsQueueBackpressureWaitCycles;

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
        ctx.header->queues[ctx.thread_idx][tail].instance_index = 0;
        ctx.header->queues[ctx.thread_idx][tail].buffer_ptr = buffer_ptr;
        ctx.header->queues[ctx.thread_idx][tail].buffer_seq = buffer_seq;
        const auto *buffer = reinterpret_cast<const ScopeStatsBuffer *>(buffer_ptr);
        ctx.header->queues[ctx.thread_idx][tail].record_count = buffer->count;
        ctx.header->queues[ctx.thread_idx][tail].recording_key = buffer->run_epoch;
        ctx.header->queues[ctx.thread_idx][tail].execution_sequence = buffer->execution_sequence;
        simpler::dfx::device_execution::count_ready(DfxExecutionFeature::ScopeStats);
    }

    static void account_dropped(Context, State *state, uint32_t count) {
        saturating_add(state->dropped_record_count, count);
        simpler::dfx::device_execution::count_dropped(DfxExecutionFeature::ScopeStats, count);
    }
    // Reported once per successful commit, with the count read before the
    // ready-queue tail advanced. What the producer handed over is not derivable
    // from total and dropped: a buffer can be committed and still be lost to the
    // host afterwards, which only the difference against the host's receipt
    // count shows.
    static void on_publish_committed(Context, State *state, uint32_t committed) {
        saturating_add(state->published_record_count, committed);
        saturating_add(state->published_buffer_count, 1);
    }
    // Stamp the acquiring run's identity onto the buffer. This is the only
    // point that writes it: the engine calls the hook after advancing
    // `current_buf_seq` and before its own `wmb()`, so the stamp is published
    // by that fence — ahead of the first record the producer writes, and ahead
    // of the `enqueue_ready` that makes the buffer reachable by the host.
    //
    // The epoch comes from the platform getter rather than a module field
    // because the generic engine owns neither: it is published by the AICPU
    // kernel entry before `aicpu_execute`, and every acquisition here happens
    // inside it. Zero means the host provided no run identity.
    static void on_pop_success(Context, State *state, Buffer *buffer) {
        buffer->run_epoch = simpler::dfx::device_execution::recording_key();
        buffer->execution_sequence = simpler::dfx::device_execution::sequence();
        buffer->local_seq = state->current_buf_seq;
    }
    static void on_current_cleared(Context, State *) {}
    static void on_no_replacement(Context, State *) {}
    static void on_enqueue_failed(Context, State *, Buffer *) {}
    static void on_null_free_slot(Context, State *) {}
    static void on_switch_complete(Context, State *, Buffer *) {}
};

using ScopeStatsEngine = profiling_device::DeviceProfilerEngine<ScopeStatsDeviceModule>;

ScopeStatsDeviceModule::Context scope_stats_context() {
    return ScopeStatsDeviceModule::Context{s_scope_stats_header, s_orch_thread_idx};
}

int enqueue_ready_buffer(uint64_t buffer_ptr, uint32_t buffer_seq) {
    return ScopeStatsEngine::enqueue_ready(scope_stats_context(), buffer_ptr, buffer_seq);
}

// Pop a free buffer into current_buf_ptr. Returns true if one was available.
bool pop_free_buffer() {
    if (s_scope_stats_state == nullptr) return false;
    return ScopeStatsEngine::pop_free(
               scope_stats_context(), s_scope_stats_state, s_scope_stats_state->current_buf_seq
           ) != nullptr;
}

// Commit the full current buffer to the ready_queue before popping a
// replacement. If no replacement is available, later records drop until host
// replenishes free_queue.
void switch_buffer() { ScopeStatsEngine::switch_buffer(scope_stats_context(), s_scope_stats_state); }

// Unroll a wrapping heap byte offset into a monotonic value using the
// accumulated wrap count for this ring/side and the registered heap capacity.
// With monotonic heap_start/heap_end, every host-side delta (real_occupancy,
// scope_alloc, high-water) is an exact subtraction regardless of wrap count.
inline uint64_t unroll_heap_offset(uint64_t offset, int ring_id, int side) {
    if (s_scope_stats_header == nullptr) return offset;
    if (ring_id < 0 || ring_id >= SCOPE_STATS_MAX_RING_DEPTH) return offset;
    return offset + s_heap_wraps[ring_id][side] * s_scope_stats_header->heap_cap[ring_id];
}

// Append one record carrying the task/heap ring start/end and tensormap usage,
// tagged with the current depth/site and the boundary phase. Called once per
// scope boundary.
void append_record_snapshot(
    int ring_id, int16_t phase, int32_t task_start, int32_t task_end, uint64_t heap_start, uint64_t heap_end,
    int32_t dep_pool_start, int32_t dep_pool_end, int32_t tensormap_used
) {
    if (s_scope_stats_state == nullptr) return;
    // Single volatile read of current_buf_ptr (re-read only after a pop/switch).
    uint64_t cur = s_scope_stats_state->current_buf_ptr;
    if (cur == 0) {
        pop_free_buffer();
        cur = s_scope_stats_state->current_buf_ptr;
    }
    ScopeStatsBuffer *buf = reinterpret_cast<ScopeStatsBuffer *>(cur);
    // Single volatile read of buf->count (reused as the write index below).
    uint32_t idx = (buf != nullptr) ? buf->count : 0;
    if (buf != nullptr && idx >= static_cast<uint32_t>(PLATFORM_SCOPE_STATS_RECORDS_PER_BUFFER)) {
        switch_buffer();
        cur = s_scope_stats_state->current_buf_ptr;
        buf = reinterpret_cast<ScopeStatsBuffer *>(cur);
        idx = (buf != nullptr) ? buf->count : 0;
    }
    saturating_add(s_scope_stats_state->total_record_count, 1);
    if (buf == nullptr) {
        saturating_add(s_scope_stats_state->dropped_record_count, 1);
        simpler::dfx::device_execution::count_dropped(DfxExecutionFeature::ScopeStats, 1);
        return;
    }
    ScopeStatsRecord &rec = buf->records[idx];
    copy_basename(rec.site_file_basename, s_scope_site_file[scope_stats_depth]);
    rec.site_line = s_scope_site_line[scope_stats_depth];
    rec.depth = static_cast<int16_t>(scope_stats_depth);
    rec.ring_id = static_cast<int16_t>(ring_id);
    rec.phase = phase;
    rec._pad = 0;
    rec.task_start = task_start;
    rec.task_end = task_end;
    rec.dep_pool_start = dep_pool_start;
    rec.dep_pool_end = dep_pool_end;
    rec.tensormap_used = tensormap_used;
    rec.heap_start = unroll_heap_offset(heap_start, ring_id, SCOPE_STATS_HEAP_SIDE_RECLAIM);
    rec.heap_end = unroll_heap_offset(heap_end, ring_id, SCOPE_STATS_HEAP_SIDE_ALLOC);
    buf->count = idx + 1;
}

}  // namespace

// ---------------------------------------------------------------------------
// Setter symbols — always exported, unconditionally compiled
// ---------------------------------------------------------------------------

extern "C" void set_scope_stats_enabled(bool enable) { scope_stats_enabled = enable; }

extern "C" bool is_scope_stats_enabled() { return scope_stats_enabled; }

extern "C" void set_platform_scope_stats_base(uint64_t scope_stats_data_base) {
    void *base = reinterpret_cast<void *>(scope_stats_data_base);
    if (base != nullptr) {
        s_scope_stats_header = get_scope_stats_header(base);
        s_scope_stats_state = get_scope_stats_buffer_state(base, /*instance_index=*/0);
    } else {
        s_scope_stats_header = nullptr;
        s_scope_stats_state = nullptr;
    }
    // Reset collector-local statics so a prior run that crashed mid-scope (or
    // reused the same AICPU .so process) can't leak stale depth/peak data into
    // the new run's records. The shared header/free_queue is host-owned — the
    // host already zeroed it at init, so this no longer touches shared memory.
    scope_stats_depth = -1;
    s_pending_site_file = nullptr;
    s_pending_site_line = 0;
    memset(s_scope_site_file, 0, sizeof(s_scope_site_file));
    memset(s_scope_site_line, 0, sizeof(s_scope_site_line));
    memset(s_scope_ring, 0, sizeof(s_scope_ring));
    memset(s_heap_wraps, 0, sizeof(s_heap_wraps));
}

void scope_stats_aicpu_set_orch_thread_idx(int thread_idx) { s_orch_thread_idx = thread_idx; }

extern "C" void set_platform_scope_stats_run_terminal(uint64_t bank) { s_run_terminal_bank = bank; }

extern "C" void scope_stats_aicpu_begin_run() {
    if (!scope_stats_enabled || s_scope_stats_state == nullptr) return;
    // Both collection modes reset at the producer boundary, after the previous
    // operator has stopped. Host admission never writes this accounting state.
    s_scope_stats_state->total_record_count = 0;
    s_scope_stats_state->dropped_record_count = 0;
    s_scope_stats_state->published_record_count = 0;
    s_scope_stats_state->published_buffer_count = 0;

    // A buffer the producer still holds across a run boundary is this run's to
    // reuse: AICPU is the free queue's consumer and never its producer, so
    // releasing the pointer would strand the buffer instead of returning it.
    // Re-stamping it here is what makes the records it then collects this run's,
    // and the predecessor already accounted for whatever it held.
    if (s_scope_stats_state->current_buf_ptr != 0) {
        auto *held = reinterpret_cast<ScopeStatsBuffer *>(s_scope_stats_state->current_buf_ptr);
        held->count = 0;
        held->run_epoch = simpler::dfx::device_execution::recording_key();
        held->execution_sequence = simpler::dfx::device_execution::sequence();
        held->local_seq = s_scope_stats_state->current_buf_seq;
    }
    wmb();
    s_scope_stats_state->run_epoch = simpler::dfx::device_execution::recording_key();
    wmb();

    simpler::dfx::terminal::begin_run(
        s_run_terminal_bank, SCOPE_STATS_TERMINAL_PRODUCERS, SCOPE_STATS_TERMINAL_PRODUCER,
        simpler::dfx::device_execution::recording_key()
    );
}

extern "C" void scope_stats_aicpu_close_run() {
    if (!scope_stats_enabled || s_scope_stats_state == nullptr) return;

    uint32_t live_at_close = 0;
    const uint64_t held_ptr = s_scope_stats_state->current_buf_ptr;
    if (held_ptr != 0) {
        live_at_close = reinterpret_cast<const ScopeStatsBuffer *>(held_ptr)->count;
    }

    DiagnosticRunTerminalCounts counts{};
    counts.total = s_scope_stats_state->total_record_count;
    counts.dropped = s_scope_stats_state->dropped_record_count;
    counts.published_records = s_scope_stats_state->published_record_count;
    counts.published_buffers = s_scope_stats_state->published_buffer_count;
    counts.live_at_close = live_at_close;
    counts.fatal_latched = s_scope_stats_header != nullptr ? s_scope_stats_header->fatal_latched : 0;

    simpler::dfx::terminal::publish(
        s_run_terminal_bank, SCOPE_STATS_TERMINAL_PRODUCERS, SCOPE_STATS_TERMINAL_PRODUCER,
        simpler::dfx::device_execution::recording_key(), counts
    );
}

void scope_stats_aicpu_flush_buffers() {
    if (!scope_stats_enabled || s_scope_stats_state == nullptr) {
        return;
    }
    rmb();
    uint64_t buf_ptr = s_scope_stats_state->current_buf_ptr;
    if (buf_ptr == 0) {
        return;  // Idempotent: nothing in flight.
    }
    ScopeStatsBuffer *buf = reinterpret_cast<ScopeStatsBuffer *>(buf_ptr);
    if (buf->count == 0) {
        return;
    }

    uint32_t seq = s_scope_stats_state->current_buf_seq;
    const uint32_t committed = buf->count;
    int rc = enqueue_ready_buffer(buf_ptr, seq);
    if (rc == 0) {
        LOG_INFO("scope_stats: flushed buffer with %u records", committed);
        saturating_add(s_scope_stats_state->published_record_count, committed);
        saturating_add(s_scope_stats_state->published_buffer_count, 1);
        // The host owns the buffer from the moment the ready-queue tail
        // advances, and returns it through the free queue it alone produces
        // into, so the producer drops its pointer here.
        s_scope_stats_state->current_buf_ptr = 0;
    } else {
        LOG_ERROR("scope_stats: flush failed (ready_queue full), %u records dropped", committed);
        saturating_add(s_scope_stats_state->dropped_record_count, committed);
        simpler::dfx::device_execution::count_dropped(DfxExecutionFeature::ScopeStats, committed);
        buf->count = 0;
        // The pointer stays: an unsuccessful enqueue handed nothing over, and
        // only this producer can give the buffer back — by reusing it, which the
        // next run's init re-stamps it for.
    }
    wmb();
}

// ---------------------------------------------------------------------------
// Scope lifecycle probes
// ---------------------------------------------------------------------------

extern "C" void scope_stats_set_pending_site(const char *file, int line) {
    s_pending_site_file = file;
    s_pending_site_line = line;
}

// Push depth/site and emit the begin-boundary record (ring start/end + usage).
extern "C" void scope_stats_begin(
    int ring_id, int32_t task_start, int32_t task_end, uint64_t heap_start, uint64_t heap_end, int32_t dep_pool_start,
    int32_t dep_pool_end, int32_t tensormap_used
) {
    if (!scope_stats_enabled) return;
    if (scope_stats_depth + 1 >= SCOPE_STATS_MAX_SCOPE_DEPTH) return;
    int32_t d = ++scope_stats_depth;
    s_scope_site_file[d] = s_pending_site_file;
    s_scope_site_line[d] = s_pending_site_line;
    s_scope_ring[d] = ring_id;
    s_pending_site_file = nullptr;
    s_pending_site_line = 0;
    append_record_snapshot(
        ring_id, SCOPE_STATS_PHASE_BEGIN, task_start, task_end, heap_start, heap_end, dep_pool_start, dep_pool_end,
        tensormap_used
    );
}

// Emit the end-boundary record, then tear down depth/site.
extern "C" void scope_stats_end(
    int ring_id, int32_t task_start, int32_t task_end, uint64_t heap_start, uint64_t heap_end, int32_t dep_pool_start,
    int32_t dep_pool_end, int32_t tensormap_used
) {
    if (!scope_stats_enabled) return;
    if (scope_stats_depth < 0) return;
    int32_t d = scope_stats_depth;
    append_record_snapshot(
        ring_id, SCOPE_STATS_PHASE_END, task_start, task_end, heap_start, heap_end, dep_pool_start, dep_pool_end,
        tensormap_used
    );
    s_scope_site_file[d] = nullptr;
    s_scope_site_line[d] = 0;
    --scope_stats_depth;
}

extern "C" void scope_stats_on_fatal() {
    if (!scope_stats_enabled) return;
    if (s_scope_stats_header == nullptr) return;
    s_scope_stats_header->fatal_latched = 1;
    wmb();
    // Deliver the partial buffer to the host before the abort unwinds.
    scope_stats_aicpu_flush_buffers();
}

// ---------------------------------------------------------------------------
// Capacity registration — called by runtime at init
// ---------------------------------------------------------------------------

extern "C" void
scope_stats_set_ring_capacity(int ring_id, int32_t window_cap, uint64_t heap_cap, int32_t dep_pool_cap) {
    if (!s_scope_stats_header) return;
    if (ring_id < 0 || ring_id >= SCOPE_STATS_MAX_RING_DEPTH) return;
    s_scope_stats_header->task_window_cap[ring_id] = window_cap;
    s_scope_stats_header->heap_cap[ring_id] = heap_cap;
    s_scope_stats_header->dep_pool_cap[ring_id] = dep_pool_cap;
}

extern "C" void scope_stats_set_tensormap_capacity(int32_t cap) {
    if (!s_scope_stats_header) return;
    s_scope_stats_header->tensormap_cap = cap;
}

extern "C" void scope_stats_note_heap_wrap(int side) {
    if (!scope_stats_enabled) return;
    if (scope_stats_depth < 0) return;  // wrap outside any scope — unattributable
    if (side != SCOPE_STATS_HEAP_SIDE_ALLOC && side != SCOPE_STATS_HEAP_SIDE_RECLAIM) return;
    int ring_id = s_scope_ring[scope_stats_depth];
    if (ring_id < 0 || ring_id >= SCOPE_STATS_MAX_RING_DEPTH) return;
    s_heap_wraps[ring_id][side] += 1;
}
