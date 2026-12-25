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
 * Ring — unified slot + heap allocator for L3+ distributed workers.
 *
 * A single structure owns three correlated per-task resources:
 *
 *   1. A monotonic task id (`next_task_id_`), allocated by the Orchestrator.
 *      The id is NOT masked into a fixed-size window — slot state lives in
 *      parent-process heap (never crossed into child workers), so a ring index
 *      buys us nothing at L3 (see the plan's L2 Consistency Audit, allowed
 *      exception #6). Of the two L2 `TaskAllocator`s only
 *      tensormap_and_ringbuffer's masks; host_build_graph's never wraps either.
 *   2. `MAX_RING_DEPTH` independent shared-memory heap slabs (Strict-1,
 *      matches L2's `CHIP_MAX_RING_DEPTH = 4`). Each slab has its own
 *      `mmap(MAP_SHARED)` region, bump cursor, FIFO reclamation pointer,
 *      mutex and cv. Slot → ring mapping is driven by scope depth:
 *         ring_idx = min(scope_depth, MAX_RING_DEPTH - 1)
 *      Scopes on different rings reclaim independently. Deeper scopes
 *      share the innermost FIFO. A mapping taken before any fork is
 *      inherited by every child process at the same virtual address.
 *   3. The per-task scheduling state (`TaskSlotState`). Live slot addresses
 *      stay stable even when a resident orchestration discards earlier,
 *      consumed Groups. Only tasks with a heap slab occupy a FIFO position.
 *      A slot-only task can retire independently of every heap.
 *
 * Back-pressure: only the heap can be full, and per-ring. `alloc(bytes,
 * scope_depth)` picks a ring, spin-waits on that ring's cv; if no progress
 * is made for `timeout_ms` it throws `std::runtime_error`. Other rings
 * remain usable while one ring is full.
 *
 * Lifecycle:
 *
 *   Worker.run() → orch submits N tasks → each submit calls
 *   `ring.alloc(bytes, scope_depth)` (task id allocated, slot state
 *   constructed, optional slab carved) → scheduler dispatches → workers run →
 *   on_consumed calls `ring.release(id)` → drain waits until `active_count() == 0` →
 *   `ring.reset_to_empty()` resets every ring's cursors and drops all slot
 *   states so the next run starts fresh.
 */

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "types.h"

// User-facing output alignment (Strict-3; matches L2 PACKED_OUTPUT_ALIGN).
static constexpr uint64_t HEAP_ALIGN = 1024;

// Default PER-RING heap size. Total VA reservation is this value times
// MAX_RING_DEPTH (default 4 GiB across 4 rings of 1 GiB each).
static constexpr uint64_t DEFAULT_HEAP_RING_SIZE = 1ULL << 30;

// Default back-pressure timeout (ms). Surfaces as std::runtime_error when the
// target ring makes no progress for this long — acts as a deadlock detector.
static constexpr uint32_t ALLOC_TIMEOUT_MS = 10000;

// Align an unsigned value up to the next multiple of `align` (must be power of 2).
inline uint64_t align_up(uint64_t v, uint64_t align) { return (v + align - 1) & ~(align - 1); }

// Scope-depth → ring-index mapping. `scope_depth` is L2-style 0-based (the
// outermost open scope is 0); deeper scopes share the innermost ring.
inline int32_t ring_idx_for_scope(int32_t scope_depth) {
    if (scope_depth < 0) scope_depth = 0;
    return scope_depth < MAX_RING_DEPTH ? scope_depth : MAX_RING_DEPTH - 1;
}

struct AllocResult {
    TaskSlot slot{INVALID_SLOT};
    void *heap_ptr{nullptr};
    uint64_t heap_end_offset{0};  // byte offset within the selected ring's heap
    int32_t ring_idx{0};
};

// One resident builder and one scheduler share the same loop mutex.
// At a pass boundary, let a blocked builder retire consumed slots before
// the busy scheduler can reacquire the mutex for another traversal.
class FeedbackRetirement {
public:
    std::unique_lock<std::mutex> acquire(std::mutex &loop) {
        std::unique_lock<std::mutex> lock(loop, std::try_to_lock);
        if (!lock) {
            pending_.store(true, std::memory_order_release);
            lock.lock();
            // Clear under the loop mutex so the scheduler cannot miss the
            // wakeup. It resumes only after retirement releases the mutex.
            pending_.store(false, std::memory_order_release);
            resumed_.notify_one();
        }
        return lock;
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }

    void yield_if_pending(std::unique_lock<std::mutex> &loop) {
        if (pending()) {
            resumed_.wait(loop, [this] {
                return !pending();
            });
        }
    }

private:
    std::atomic<bool> pending_{false};
    std::condition_variable resumed_;
};

class Ring {
public:
    Ring() = default;
    ~Ring();

    Ring(const Ring &) = delete;
    Ring &operator=(const Ring &) = delete;

    // Initialise `MAX_RING_DEPTH` heap rings, each of `heap_bytes`
    // (MAP_SHARED | MAP_ANONYMOUS). Total VA reservation is
    //   MAX_RING_DEPTH * heap_bytes.
    // `heap_bytes == 0` disables all heaps — `alloc(0, …)` still hands out
    // slots but any `alloc(bytes>0, …)` throws. `timeout_ms == 0` selects the
    // default. Must be called before any fork if the heaps are to be
    // inherited by children.
    void init(uint64_t heap_bytes = DEFAULT_HEAP_RING_SIZE, uint32_t timeout_ms = ALLOC_TIMEOUT_MS);
    void init_shared(uint64_t heap_bytes, const std::vector<int> &fds, uint32_t timeout_ms = ALLOC_TIMEOUT_MS);
    std::vector<int> shared_fds() const;

    // Allocate a slot and, if `bytes > 0`, a heap slab from the ring chosen
    // by `scope_depth` (L2-style 0-based: 0 is the outermost scope). The
    // slot's `ring_idx` / `ring_slot_idx` are stamped into the slot state
    // before this call returns.
    //
    // Blocks on the selected ring's cv; throws `std::runtime_error` on
    // timeout. Returns the sentinel `{INVALID_SLOT, nullptr, 0, 0}` on
    // `shutdown()`. `bytes` is rounded up to `HEAP_ALIGN`. Passing `0`
    // skips the heap bump entirely (slot-only allocation).
    AllocResult alloc(uint64_t bytes = 0, int32_t scope_depth = 0);

    uint8_t *resolve_local_heap(const BufferDescriptor &descriptor) const;
    BufferDescriptor shared_descriptor(uint64_t address, uint64_t nbytes, const CanonicalIdentity &identity) const;

    // Slot-only tasks release immediately. Slab reclamation advances the
    // selected heap's tail in FIFO order. Safe from any thread.
    void release(TaskSlot slot);

    // Stable for a live slot. Invalid and retired ids return nullptr.
    TaskSlotState *slot_state(TaskSlot slot);

    // Rewind every ring's cursors and drop
    // all slot states. Requires that no slots are currently live
    // (`active_count() == 0`) and no registered runs remain.
    void reset_to_empty();

    int32_t active_count() const;
    int32_t next_task_id() const;

    // Per-ring introspection (tests + tooling).
    void *heap_base(int32_t ring_idx) const;
    uint64_t heap_size(int32_t ring_idx) const;
    uint64_t heap_top(int32_t ring_idx) const;
    uint64_t heap_tail(int32_t ring_idx) const;

    void shutdown();

    FeedbackRetirement &feedback_retirement() { return feedback_retirement_; }

private:
    friend class Orchestrator;
    // Retirement requires consumed slots and exclusion of scheduler access.
    void retire_consumed(TaskSlot first, TaskSlot end);
    RunId slot_run_id(TaskSlot slot) const;

    // One scope-layer heap ring. `MAX_RING_DEPTH` instances live side by
    // side; the slot table and `next_task_id_` remain global (parent-heap
    // bookkeeping — see docs/orchestrator.md §5).
    struct HeapRing {
        // mmap region
        void *base{nullptr};
        uint64_t size{0};
        uint64_t top{0};   // next free byte (bump head, can wrap)
        uint64_t tail{0};  // oldest live byte (derived from last_alive_)
        bool mapped{false};
        int fd{-1};

        // Keep only outstanding heap positions. A live slot's ring_slot_idx
        // is absolute, so removing the FIFO prefix never renumbers it.
        struct Position {
            uint64_t heap_end;
            bool released;
        };
        std::deque<Position> positions;
        int32_t last_alive{0};

        mutable std::mutex mu;
        std::condition_variable cv;

        HeapRing() = default;
        HeapRing(const HeapRing &) = delete;
        HeapRing &operator=(const HeapRing &) = delete;
    };

    uint32_t timeout_ms_{ALLOC_TIMEOUT_MS};

    // Monotonic across all rings within a run. Reset to 0 by `reset_to_empty`.
    int32_t next_task_id_{0};

    // Negative ring_slot_idx values are outside the heap FIFO.
    static constexpr int32_t kSlotOnly = -1;
    static constexpr int32_t kReleasedSlotOnly = -2;
    int32_t live_slot_only_{0};

    // Rehash and removal of other ids preserve live slot addresses.
    std::unordered_map<TaskSlot, TaskSlotState> slot_states_;

    // Guards task IDs, slot states and the slot-only count. Taken briefly during
    // `alloc()` (between picking the task id and pushing the state) and by
    // `slot_state()` / `reset_to_empty()` / `next_task_id()` readers. Not
    // held during the per-ring back-pressure wait — each HeapRing has its
    // own mu / cv for that.
    mutable std::mutex slots_mu_;

    // The 4 scope-layer heap rings (Strict-1).
    std::array<HeapRing, MAX_RING_DEPTH> rings_;

    // Process-wide shutdown flag (atomic so every ring's waiter sees it
    // without holding that ring's mu_).
    std::atomic<bool> shutdown_{false};
    FeedbackRetirement feedback_retirement_;

    // Helpers — `try_bump_ring_heap_locked` runs under `ring.mu`;
    // `advance_last_alive_locked` runs under `ring.mu`.
    bool try_bump_ring_heap_locked(HeapRing &ring, uint64_t aligned_bytes, void *&out_ptr, uint64_t &out_end);
    void advance_last_alive_locked(HeapRing &ring);

    // Ring-index validation for the public introspection accessors.
    const HeapRing &ring_at(int32_t ring_idx) const;
    void release_heaps();
};
