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
 * Shared Memory Layout
 *
 * Defines the shared memory structure for Orchestrator-Scheduler communication.
 *
 * Memory Layout:
 *   +---------------------------+
 *   | SharedMemoryHeader        |  (task count + segment pointers + scheduler error state)
 *   +---------------------------+
 *   | ChipTaskStorage[]         |  (descriptor + slot state + payload, per task)
 *   | std::atomic<ChipTaskState>[] |  (progress state, one byte per task)
 *   +---------------------------+
 *   | fanin / tensor / scalar   |  (the argument pools payloads name by delta)
 *   +---------------------------+
 *
 * Design principles:
 * - Only data needed for Orchestrator<->Scheduler communication is here
 * - TensorMap, scope_stack and ready_queues are in private memory
 * - Synchronization via atomic counters/flags (no locks needed for single-word R/W)
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include <stddef.h>

#include <cassert>

#include "utils/device_arena.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/runtime_status.h"

// =============================================================================
// Shared Memory Header
// =============================================================================

struct SharedMemoryHandle;

/**
 * The task table's header in shared memory.
 *
 * Groups the run's task total and the pointers to the slot-pitched segments.
 * Pointers are host-side only (set by setup_pointers, invalid on device).
 *
 * The run's task total sits here too, as a plain scalar. The graph is complete
 * before the device starts, so the host writes it once into the mirror after
 * orchestration and the restack ships it with the rest of the header; the device
 * only ever reads it. Nothing publishes it incrementally, so it needs neither an
 * atomic nor a cache line of its own.
 */
struct alignas(64) SharedMemoryTaskHeader {
    // The task storage array (host-side, set by setup_pointers). One entry per slot,
    // holding that task's descriptor, slot state and payload — see ChipTaskStorage.
    ChipTaskStorage *task_storage;

    // Polling-progress state (device-addressed array, one ChipTaskState byte per
    // slot): PENDING -> PUBLISHED -> COMPLETED. Writers = the total-reaching
    // publisher at account_published_blocks (PUBLISHED) and the task's completer
    // at on_mixed_task_complete (COMPLETED); readers = consumer fanin polling
    // (is_completed) and the ED publish scan (is_published). Reset per-slot in
    // orch::prepare_task as each slot is claimed. Indexed by local task id, like
    // the storage array — so it covers GLOBAL tasks only. A SUB_TASK holds
    // no slot here and publishes completion through its GraphExecution's array
    // of the same shape; the Graph's outer shell is the GLOBAL task that carries
    // the byte for the whole body.
    //
    // A byte array of its own rather than a field of ChipTaskStorage: a fanin scan
    // reads many producers' states at once, which one cache line answers here and
    // would take one line per producer inside the storage stride.
    //
    // A hidden-alloc task is the one byte the host presets to COMPLETED: it
    // completes during orchestration rather than on device, and a consumer polls
    // this array to see it.
    //
    // Reads are only meaningful under the init-on-write discipline above, and
    // the ordered comparisons make that stricter than a bit test would: an
    // unwritten byte holds whatever the device memory held, and every value but
    // PENDING and PUBLISHED reads as completed. Nothing reads a slot the
    // orchestrator has not claimed — total_tasks bounds every walk, and the
    // claim resets the byte — which is what keeps the tail out of reach.
    std::atomic<ChipTaskState> *task_states;

    // Tasks this run submitted, i.e. the slot count the two segments above are
    // pitched to. Written once by the host after orchestration (run_host_orchestration)
    // and read-only from then on, so it packs into the padding rather than taking a
    // line of its own. Bounds every slot-indexed walk: no slot at or above it was
    // claimed, and the bytes past task_states[total_tasks - 1] are not states.
    int32_t total_tasks;

    // An onboard launch relocates this pointer to its immutable task records.
    // task_storage always names the writable records after the handle attaches.
    const ChipTaskStorage *initial_storage;

    // The byte holds a ChipTaskState and only ever advances:
    //   PENDING -> PUBLISHED -> COMPLETED
    // Both transitions are plain stores; monotonicity is by construction, not
    // by encoding. The total-reaching publisher stores PUBLISHED before its
    // batch's MMIO token writes, every block's FIN follows its token, and the
    // all-FIN completer stores COMPLETED — so PUBLISHED ≺ token ≺ FIN ≺
    // COMPLETED and no writer can regress the byte. Readers use ordered
    // comparisons: COMPLETED implies published (a finished task occupies no
    // cores), which is what lets a tracked producer that never publishes
    // (DUMMY, predicate-retired) release its publish-list waiters through the
    // completion store alone.

    bool is_completed(int32_t local_id, std::memory_order order = std::memory_order_acquire) const {
        return task_states[local_id].load(order) >= CHIP_TASK_COMPLETED;
    }

    void store_completed(int32_t local_id, std::memory_order order = std::memory_order_release) const {
        task_states[local_id].store(CHIP_TASK_COMPLETED, order);
    }

    bool is_published(int32_t local_id, std::memory_order order = std::memory_order_acquire) const {
        return task_states[local_id].load(order) >= CHIP_TASK_PUBLISHED;
    }

    void store_published(int32_t local_id, std::memory_order order = std::memory_order_release) const {
        task_states[local_id].store(CHIP_TASK_PUBLISHED, order);
    }

    void reset_task_state(int32_t local_id) const {
        task_states[local_id].store(CHIP_TASK_PENDING, std::memory_order_relaxed);
    }

    // Serial invocation boundary: no scheduler or completion writer may still use this table.
    // Restore all producers before classification can inspect their state or register a waiter.
    void reset_execution_state(const ChipTaskStorage *initial = nullptr) {
        reset_execution_state_range(0, total_tasks, initial);
    }

    // Disjoint ranges may initialize concurrently; all ranges must finish before any reader runs.
    void reset_execution_state_range(int32_t begin, int32_t end, const ChipTaskStorage *initial = nullptr) {
        assert(begin >= 0 && begin <= end && end <= total_tasks);
        for (int32_t id = begin; id < end; ++id) {
            auto &entry = task_storage[id];
            if (initial != nullptr) entry.bind_initial_task(initial[id]);
            entry.slot.reset_execution_state();
            entry.payload.reset_execution_state();
            task_states[id].store(entry.slot.initial_task_state, std::memory_order_relaxed);
        }
    }

    // A task id is its own storage index, so the three records it names are reached
    // by one index into one array.
    ChipTaskStorage &storage_at(int32_t local_id) { return task_storage[local_id]; }
    TaskDescriptor &get_task_by_task_id(int32_t local_id) { return task_storage[local_id].task; }
    ChipTaskSlotState &get_slot_state_by_task_id(int32_t local_id) { return task_storage[local_id].slot; }
};

static_assert(sizeof(SharedMemoryTaskHeader) == 64, "SharedMemoryTaskHeader layout drift");
static_assert(offsetof(SharedMemoryTaskHeader, task_storage) == 0, "SharedMemoryTaskHeader task_storage layout drift");
// The device reads this one out of the H2D'd header, so it is pinned separately from the
// segment pointers above, which are host-side only.
static_assert(offsetof(SharedMemoryTaskHeader, total_tasks) == 16, "SharedMemoryTaskHeader total_tasks layout drift");

/**
 * Shared memory header structure
 *
 * Contains the task table's header plus the scheduler's error state.
 */
struct alignas(CHIP_ALIGN_SIZE) SharedMemoryHeader {
    // === TASK TABLE HEADER (set once at init) ===
    SharedMemoryTaskHeader tasks;

    // === ERROR REPORTING ===

    // Scheduler error state. Written by scheduler threads on timeout; read by the
    // scheduler's own cold path and, after a failed run, by the host through a D2H
    // copy of this header. The orchestrator runs on the host and latches its own
    // fatal code in OrchestratorState, so no orchestrator error crosses here.
    std::atomic<uint32_t> sched_error_bitmap;  // Bit X set = thread X had error
    std::atomic<int32_t> sched_error_code;     // Scheduler error selected for this run
    std::atomic<int32_t> sched_error_thread;   // Reporting thread, or -1 when unavailable

    // Exclusive invocation initialization, before publishing readiness to schedulers.
    // Historical fault evidence belongs to NativeInvocationEvidence, not this header.
    void reset_execution_state(const ChipTaskStorage *initial = nullptr) {
        tasks.reset_execution_state(initial);
        reset_scheduler_errors();
    }

    void reset_scheduler_errors() {
        sched_error_bitmap.store(0, std::memory_order_relaxed);
        sched_error_code.store(SIMPLER_ERROR_NONE, std::memory_order_relaxed);
        sched_error_thread.store(-1, std::memory_order_relaxed);
    }
};

static_assert(sizeof(SharedMemoryHeader) == 128, "SharedMemoryHeader layout drift");
static_assert(
    offsetof(SharedMemoryHeader, sched_error_bitmap) == 64, "SharedMemoryHeader sched_error_bitmap layout drift"
);

// =============================================================================
// Shared Memory Handle
// =============================================================================

/**
 * Handle for shared memory lifecycle management (create/destroy).
 * Runtime components (orchestrator, scheduler) use SharedMemoryHeader* directly.
 */
struct SharedMemoryHandle {
    void *sm_base;     // Base address of shared memory
    uint64_t sm_size;  // Total size of shared memory

    SharedMemoryHeader *header;

    // Ownership flag
    bool is_owner;  // True if this handle allocated the memory

    // === Static helpers ===

    // Bytes an SM image spans when dimensioned for `max_tasks` slots — the count
    // the bind resolved from runtime_env.ring_task_window.
    static uint64_t calculate_size(uint64_t max_tasks);

    // UT convenience: reserve wrapper + sm_base on `arena`, commit, and init using
    // default CHIP_DEFAULT_GRAPH_TASKS. Only valid when the arena is otherwise empty
    // (the call performs the single commit). All memory is owned by the arena —
    // caller must not call destroy().
    static SharedMemoryHandle *create_and_init_default(DeviceArena &arena);

    // === Instance methods ===

    // In-place init for caller-provided wrapper storage (e.g. a region carved
    // out of a DeviceArena). Sets is_owner = false, calls setup_pointers and
    // init_header. Returns false when `sm_size` is too small for `max_tasks`.
    bool init(void *sm_base, uint64_t sm_size, uint64_t max_tasks);

    // Attach to an ALREADY-populated shared memory region: point the handle and
    // the task header's segment pointers (storage / task states)
    // at `sm_base`, but do NOT reset the slot states.
    // Used by host_build_graph host-orch, where the host orchestrator populated
    // the SM and H2D'd it; the device must re-point at its own SM base without
    // wiping the contents (unlike init, which also resets the header).
    //
    // `live_slots` is the pitch the uploaded arrays were laid out with — the
    // number of slots the host actually submitted, not the `max_tasks` the mirror
    // was dimensioned for. It must match what the host used or every segment past
    // the storage resolves to the wrong address, so both sides derive it from
    // the same count.
    // Every task id is below it, and indexes its slot directly.
    //
    // `image_bytes` is what the host shipped, pools included. The device cannot
    // recompute it — the pool extents are the bind's cursors, which only the host saw
    // — and it does not need to: a payload names its argument regions by delta, so no
    // pool base is resolved here. The value bounds the region and checks the int32
    // delta reach.
    bool
    attach_populated(void *sm_base, uint64_t sm_size, uint64_t max_tasks, uint64_t live_slots, uint64_t image_bytes);

    void destroy();

private:
    void init_header();
    // `pitch` is the slot count the arrays are dimensioned for. init passes the
    // mirror's reservation (what the orchestrator writes into); attach_populated
    // passes the submitted count (the compacted image that shipped).
    void setup_pointers(uint64_t pitch);
};

// =============================================================================
// SM Device Layout Helpers
// =============================================================================
//
// When the host pre-builds a runtime-arena image, it needs the device-side
// addresses of several SM sub-fields (the task header, the task storage
// array) so it can wire them into the scheduler init_data path without
// dereferencing the SM — the SM lives in device memory and cannot be touched
// from host.
//
// These helpers compute those addresses by offset arithmetic on the SM
// device base. Pure pointer math, no loads/stores; safe to call from host.
// The same arithmetic happens on AICPU too (via SharedMemoryHandle's
// own setup_pointers), so values are guaranteed consistent across sides.
namespace sm_layout {

inline SharedMemoryTaskHeader *task_header_addr(void *sm_dev_base) noexcept {
    return reinterpret_cast<SharedMemoryTaskHeader *>(
        static_cast<char *>(sm_dev_base) + offsetof(SharedMemoryHeader, tasks)
    );
}

// Byte offsets (from the SM base) of the image's segments. The layout is: header, then
// storage -> task_states -> the three argument pools, every segment
// CHIP_ALIGN_UP-padded. The Host supplies pool sizes for its mirror or the
// uploaded image. Attaching an existing image needs only the slot prefix.
//
// One storage segment, not three: a task's descriptor, slot state and payload sit in one
// ChipTaskStorage, so their relative positions are that type's layout and survive the
// restack's change of pitch untouched.
//
// The pools sit last because nothing on the device resolves a segment past
// task_states: a payload names its argument regions by delta, so the two
// slot-pitched offsets are all the attach path computes.
struct SegmentOffsets {
    uint64_t storage;
    uint64_t task_states;  // polling-progress ChipTaskState array (1 byte/slot)
    uint64_t fanin_pool;
    uint64_t tensor_pool;
    uint64_t scalar_pool;
    uint64_t end;  // offset just past the last segment (total image size)
};

// The task array and its states have a fixed stride. Callers supply pool
// sizes in bytes so the layout is independent of the tensor representation.
inline SegmentOffsets
segment_offsets(uint64_t slots, uint64_t fanin_bytes, uint64_t tensor_bytes, uint64_t scalar_bytes) noexcept {
    SegmentOffsets o{};
    o.storage = CHIP_ALIGN_UP(sizeof(SharedMemoryHeader), CHIP_ALIGN_SIZE);
    o.task_states = o.storage + CHIP_ALIGN_UP(slots * sizeof(ChipTaskStorage), CHIP_ALIGN_SIZE);
    o.fanin_pool = o.task_states + CHIP_ALIGN_UP(slots * sizeof(std::atomic<ChipTaskState>), CHIP_ALIGN_SIZE);
    o.tensor_pool = o.fanin_pool + CHIP_ALIGN_UP(fanin_bytes, CHIP_ALIGN_SIZE);
    o.scalar_pool = o.tensor_pool + CHIP_ALIGN_UP(tensor_bytes, CHIP_ALIGN_SIZE);
    o.end = o.scalar_pool + CHIP_ALIGN_UP(scalar_bytes, CHIP_ALIGN_SIZE);
    return o;
}

// Each per-task region starts on a cache line. The fanin and scalar regions
// need the same alignment guarantee as the two tensor strides.
static_assert(
    (CHIP_MAX_FANIN * sizeof(int32_t)) % ARG_POOL_ALIGN == 0,
    "the fanin region's cap must be a whole number of cache lines"
);
static_assert(
    (MAX_SCALAR_ARGS * sizeof(uint64_t)) % ARG_POOL_ALIGN == 0,
    "the scalar region's cap must be a whole number of cache lines"
);

// The pitch the shipped image uses for a given submitted task count. A bind that
// submits nothing still ships its header and still attaches, and a zero-length
// array has no layout, so the pitch never drops below one slot.
inline uint64_t live_slot_pitch(uint64_t submitted_tasks) noexcept {
    return submitted_tasks == 0 ? 1 : submitted_tasks;
}

}  // namespace sm_layout
