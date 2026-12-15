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

void SharedMemoryHandle::setup_pointers(uint64_t pitch) {
    char *base = (char *)sm_base;
    header = (SharedMemoryHeader *)base;

    // storage / task_states — offsets from the single source
    // of truth (sm_layout::segment_offsets), so this setup and the
    // device-address helpers cannot drift.
    //
    // Only the two slot-pitched segments, and no argument pool: the pool extents
    // differ between the mirror and the image, while these two depend on the pitch
    // alone. The orchestrator holds the mirror's pool bases; the device resolves an
    // argument region through the payload's delta and needs no base at all.
    auto off = sm_layout::segment_offsets(pitch, 0, 0, 0);
    auto &tasks = header->tasks;
    tasks.task_storage = (ChipTaskStorage *)(base + off.storage);
    tasks.task_states = (std::atomic<ChipTaskState> *)(base + off.task_states);
}

bool SharedMemoryHandle::attach_populated(
    void *sm_base_arg, uint64_t sm_size_arg, uint64_t max_tasks, uint64_t live_slots, uint64_t image_bytes
) {
    if (!sm_base_arg || sm_size_arg == 0) return false;
    // A pitch above `max_tasks` names a slot the host could not have built, and one
    // below what the host used would place every segment past the storage
    // short. This is the whole contract between the two sides, checked once at
    // attach rather than trusted.
    if (live_slots == 0 || live_slots > max_tasks) return false;
    // The image must at least hold the two slot-pitched segments; anything beyond
    // that is its argument pools, whose extents are the bind's cursors and are not
    // recomputable here. The first pool's offset is exactly where those two end.
    const uint64_t slots_end = sm_layout::segment_offsets(live_slots, 0, 0, 0).end;
    if (image_bytes < slots_end) return false;
    // The region holds the compacted image, so that is what has to fit — the
    // dimensioned size is no longer its size.
    if (sm_size_arg < image_bytes) return false;
    // A payload names its argument regions by an int32 delta from its own address, so
    // no two positions in the image may be further apart than that.
    if (image_bytes > static_cast<uint64_t>(INT32_MAX)) return false;

    sm_base = sm_base_arg;
    sm_size = sm_size_arg;
    is_owner = false;
    setup_pointers(live_slots);
    // Deliberately NO init_header: the SM already holds the host orchestrator's
    // task graph (storage entries and task states).
    return true;
}
