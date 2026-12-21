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

#pragma once

#include <cstdint>
#include <cstring>

#include "shared_memory.h"
#include "utils/device_arena.h"

namespace simpler::ut {

// The arena owns both the handle and the shared memory image. TMR also takes a per-ring heap size.
template <typename... HeapSize>
SharedMemoryHandle *make_shared_memory(DeviceArena &arena, uint64_t tasks, HeapSize... heap_size) {
    const uint64_t sm_size = SharedMemoryHandle::calculate_size(tasks);
    const size_t off_handle = arena.reserve(sizeof(SharedMemoryHandle), alignof(SharedMemoryHandle));
    const size_t off_buffer = arena.reserve(static_cast<size_t>(sm_size), CHIP_ALIGN_SIZE);
    if (arena.commit() == nullptr) return nullptr;

    auto *handle = static_cast<SharedMemoryHandle *>(arena.region_ptr(off_handle));
    std::memset(handle, 0, sizeof(*handle));
    void *buffer = arena.region_ptr(off_buffer);
    std::memset(buffer, 0, static_cast<size_t>(sm_size));
    if (!handle->init(buffer, sm_size, tasks, heap_size...)) return nullptr;
    return handle;
}

}  // namespace simpler::ut
