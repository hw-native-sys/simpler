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
#include "host_build_graph/shared_memory.h"

#include <cstdlib>
#include <cstring>

#include "host_build_graph/host/image_layout.h"
#include "utils/device_arena.h"

uint64_t SharedMemoryHandle::calculate_size(uint64_t max_tasks) {
    // Total SM size = offset just past the last segment, from the single
    // source of truth for the layout (sm_layout::segment_offsets).
    return sm_layout::segment_offsets(max_tasks).end;
}

bool SharedMemoryHandle::init(void *sm_base_arg, uint64_t sm_size_arg, uint64_t max_tasks) {
    if (!sm_base_arg || sm_size_arg == 0) return false;
    const uint64_t mirror_bytes = calculate_size(max_tasks);
    // The mirror has to stay inside an int32 delta's reach: a payload names its
    // argument regions that way, and set() leaves a field unbound rather than
    // truncating, so a pool out of reach would read back as null and be dereferenced
    // as one. attach_populated makes the same check on the shipped image.
    //
    // Tested before the region's own size, because this rejects `max_tasks` itself:
    // no region, however large, makes such a reservation usable.
    if (mirror_bytes > static_cast<uint64_t>(INT32_MAX)) return false;
    if (sm_size_arg < mirror_bytes) return false;

    sm_base = sm_base_arg;
    sm_size = sm_size_arg;
    is_owner = false;
    setup_pointers(max_tasks);
    init_header();
    return true;
}

SharedMemoryHandle *SharedMemoryHandle::create_and_init_default(DeviceArena &arena) {
    const uint64_t buffer_size = calculate_size(CHIP_DEFAULT_GRAPH_TASKS);
    const size_t off_handle = arena.reserve(sizeof(SharedMemoryHandle), alignof(SharedMemoryHandle));
    const size_t off_buffer = arena.reserve(static_cast<size_t>(buffer_size), CHIP_ALIGN_SIZE);
    if (arena.commit() == nullptr) return nullptr;

    auto *handle = static_cast<SharedMemoryHandle *>(arena.region_ptr(off_handle));
    std::memset(handle, 0, sizeof(*handle));
    void *buffer = arena.region_ptr(off_buffer);
    std::memset(buffer, 0, static_cast<size_t>(buffer_size));
    if (!handle->init(buffer, buffer_size, CHIP_DEFAULT_GRAPH_TASKS)) return nullptr;
    return handle;
}

void SharedMemoryHandle::destroy() {
    // Arena-owned wrappers (is_owner == false) are reclaimed by arena.release();
    // calling destroy on them is a no-op so existing callers stay safe.
    if (is_owner && sm_base) {
        std::free(sm_base);
        std::free(this);
    }
}

// =============================================================================
// Initialization
// =============================================================================
//
// no need init data in pool, init pool data when used
void SharedMemoryHandle::init_header() {
    // 0 until run_host_orchestration writes the run's count; init runs before
    // orchestration, so the real value is not known here yet.
    header->tasks.total_tasks = 0;

    header->reset_execution_state();

    // Per-slot init (slot.reset_for_reuse() + active_mask, and clearing the
    // progress state) happens init-on-write in orch::prepare_task as each slot
    // [0, total_tasks) is claimed, so the SM init/upload cost tracks the task
    // count, not the size the table was dimensioned for. The device reads no slot
    // past total_tasks, so the unclaimed tail is left uninitialized.
}
