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
 * tensormap_and_ringbuffer shared-memory implementation
 *
 * Implements shared memory layout and initialization
 * for Orchestrator-Scheduler communication.
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#include "shared_memory.h"
#include <inttypes.h>
#include "common/unified_log.h"

// =============================================================================
// Size Calculation
// =============================================================================

uint64_t SharedMemoryHandle::calculate_size(uint64_t task_window_size) {
    uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH];
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        task_window_sizes[r] = task_window_size;
    }
    return calculate_size_per_ring(task_window_sizes);
}

uint64_t SharedMemoryHandle::calculate_size_per_ring(const uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH]) {
    sm_layout::ChipRingSegmentOffsets offsets;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        offsets.advance(task_window_sizes[r]);
    }
    return offsets.end;
}

// =============================================================================
// Shared memory binding
// =============================================================================

bool SharedMemoryHandle::init(void *sm_base_arg, uint64_t sm_size_arg, uint64_t task_window_size, uint64_t heap_size) {
    uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH];
    uint64_t heap_sizes[CHIP_MAX_RING_DEPTH];
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        task_window_sizes[r] = task_window_size;
        heap_sizes[r] = heap_size;
    }
    return init_per_ring(sm_base_arg, sm_size_arg, task_window_sizes, heap_sizes);
}

bool SharedMemoryHandle::init_per_ring(
    void *sm_base_arg, uint64_t sm_size_arg, const uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH],
    const uint64_t heap_sizes[CHIP_MAX_RING_DEPTH]
) {
    if (!sm_base_arg || sm_size_arg == 0) return false;
    if (sm_size_arg < calculate_size_per_ring(task_window_sizes)) return false;

    sm_base = sm_base_arg;
    sm_size = sm_size_arg;
    header = static_cast<SharedMemoryHeader *>(sm_base);
    reset_for_reuse(task_window_sizes, heap_sizes);
    return true;
}

// =============================================================================
// Per-execution reset
// =============================================================================

void SharedMemoryHandle::reset_for_reuse(
    const uint64_t task_window_sizes[CHIP_MAX_RING_DEPTH], const uint64_t heap_sizes[CHIP_MAX_RING_DEPTH]
) const {
    // Shared memory is scratch even when its address is unchanged.
    auto *base = static_cast<char *>(sm_base);
    sm_layout::ChipRingSegmentOffsets offsets;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        offsets.advance(task_window_sizes[r]);
        auto &ring = header->rings[r];
        ring.fc.init();
        ring.task_window_size = task_window_sizes[r];
        ring.task_window_mask = static_cast<int32_t>(task_window_sizes[r] - 1);
        ring.heap_size = heap_sizes[r];
        ring.task_descriptors_offset = offsets.descriptors;
        ring.task_descriptors = reinterpret_cast<TaskDescriptor *>(base + offsets.descriptors);
        ring.task_payloads = reinterpret_cast<TaskPayload *>(base + offsets.payloads);
        ring.slot_states = reinterpret_cast<ChipTaskSlotState *>(base + offsets.slot_states);
    }
    header->orchestrator_done.store(0, std::memory_order_relaxed);
    header->total_size = sm_size;

    // Error reporting
    header->orch_error_code.store(SIMPLER_ERROR_NONE, std::memory_order_relaxed);
    header->sched_error_bitmap.store(0, std::memory_order_relaxed);
    header->sched_error_code.store(SIMPLER_ERROR_NONE, std::memory_order_relaxed);
    header->sched_error_thread.store(-1, std::memory_order_relaxed);
    header->sched_stall_detail.store(SIMPLER_STALL_DETAIL_NONE, std::memory_order_relaxed);
    header->sched_stall_completed.store(0, std::memory_order_relaxed);
    header->sched_stall_total.store(0, std::memory_order_relaxed);
    header->sched_stall_cnt_running.store(0, std::memory_order_relaxed);
    header->sched_stall_cnt_ready.store(0, std::memory_order_relaxed);
    header->sched_stall_cnt_waiting.store(0, std::memory_order_relaxed);
    header->sched_stall_cnt_async_wait.store(0, std::memory_order_relaxed);
    header->sched_stall_orch_done.store(0, std::memory_order_relaxed);
    header->sched_stall_task_id.store(TaskId::invalid(), std::memory_order_relaxed);
    header->sched_stall_core.store(-1, std::memory_order_relaxed);

    // No per-slot loop: TaskAllocator resets each slot before publishing it, and
    // the scheduler only scans submitted task_ids [last_task_alive,
    // current_task_index), so unsubmitted slots are never read. Per-boot reset
    // is just the header fields above; per-slot state is set lazily at submit.
}

// =============================================================================
// Debug Utilities
// =============================================================================

void SharedMemoryHandle::print_layout() {
    if (!header) return;

    SharedMemoryHeader *h = header;

    LOG_DEBUG("=== Shared Memory Layout ===");
    LOG_DEBUG("Base address:       %p", sm_base);
    LOG_DEBUG("Total size:         %" PRIu64 " bytes", h->total_size);
    LOG_DEBUG("Ring depth:         %d", CHIP_MAX_RING_DEPTH);
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        LOG_DEBUG("Ring %d:", r);
        LOG_DEBUG("  task_window_size: %" PRIu64, h->rings[r].task_window_size);
        LOG_DEBUG("  heap_size:        %" PRIu64 " bytes", h->rings[r].heap_size);
        LOG_DEBUG(
            "  descriptors_off:  %" PRIu64 " (0x%" PRIx64 ")", h->rings[r].task_descriptors_offset,
            h->rings[r].task_descriptors_offset
        );
        LOG_DEBUG("  current_task_idx: %d", h->rings[r].fc.current_task_index.load(std::memory_order_acquire));
        LOG_DEBUG("  last_task_alive:  %d", h->rings[r].fc.last_task_alive.load(std::memory_order_acquire));
    }
    LOG_DEBUG("orchestrator_done:  %d", h->orchestrator_done.load(std::memory_order_acquire));
    LOG_DEBUG("Error state:");
    LOG_DEBUG("  orch_error_code:    %d", h->orch_error_code.load(std::memory_order_relaxed));
    LOG_DEBUG("  sched_error_bitmap: 0x%x", h->sched_error_bitmap.load(std::memory_order_relaxed));
    LOG_DEBUG("  sched_error_code:   %d", h->sched_error_code.load(std::memory_order_relaxed));
    LOG_DEBUG("  sched_error_thread: %d", h->sched_error_thread.load(std::memory_order_relaxed));
    LOG_DEBUG("================================");
}

bool SharedMemoryHandle::validate() {
    if (!sm_base) return false;
    if (!header) return false;

    SharedMemoryHeader *h = header;

    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        if (!h->rings[r].fc.validate(this, r)) return false;
    }

    return true;
}

bool ChipRingFlowControl::validate(SharedMemoryHandle *handle, int32_t ring_id) const {
    if (!handle) return false;
    if (!handle->header) return false;
    if (ring_id < 0 || ring_id >= CHIP_MAX_RING_DEPTH) return false;

    const SharedMemoryHeader *h = handle->header;

    // Check that offsets are within bounds
    if (h->rings[ring_id].task_descriptors_offset >= h->total_size) return false;

    // Check pointer alignment
    if ((uintptr_t)h->rings[ring_id].task_descriptors % CHIP_ALIGN_SIZE != 0) return false;

    // Check flow control pointer sanity
    int32_t current = current_task_index.load(std::memory_order_acquire);
    int32_t last_alive = last_task_alive.load(std::memory_order_acquire);
    if (current < 0) return false;
    if (last_alive < 0) return false;

    return true;
}
