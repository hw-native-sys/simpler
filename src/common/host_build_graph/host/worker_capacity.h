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

#include <cinttypes>
#include <cstdint>

#include "common/unified_log.h"
#include "host_build_graph/shared_memory.h"
#include "worker/runtime_c_api.h"

namespace simpler::hbg {

static_assert(MAX_HEAP_CAPACITY == SIMPLER_HBG_MAX_HEAP_BYTES, "HBG max heap constant mismatch");

inline bool resolve_graph_task_capacity(uint64_t override_value, uint64_t *task_capacity) {
    *task_capacity = override_value == 0 ? CHIP_DEFAULT_GRAPH_TASKS : override_value;

    // A sub-task encodes its parent in a fixed-width field. A larger table
    // could silently truncate the parent id.
    if (*task_capacity < 1 || *task_capacity > static_cast<uint64_t>(TaskId::GLOBAL_TASK_MAX_NUM)) {
        LOG_ERROR(
            "ring_task_window=%" PRIu64 " must be in [1, %d]: a modular task's local id has to fit the parent field "
            "of the sub-task ids it mints",
            *task_capacity, TaskId::GLOBAL_TASK_MAX_NUM
        );
        return false;
    }
    // A slot state reaches its payload and descriptor through a 32-bit
    // self-relative delta, so every pair of addresses in the shared-memory
    // image must be within INT32_MAX of each other.
    const uint64_t sm_bytes = sm_layout::segment_offsets(*task_capacity).end;
    if (sm_bytes > static_cast<uint64_t>(INT32_MAX)) {
        LOG_ERROR(
            "ring_task_window=%" PRIu64 " needs a %" PRIu64 "-byte shared memory image, past the %d-byte limit "
            "a slot state's self-relative payload/descriptor delta can span",
            *task_capacity, sm_bytes, INT32_MAX
        );
        return false;
    }

    return true;
}

inline bool validate_explicit_graph_heap_capacity(uint64_t heap_capacity) {
    if (heap_capacity < SIMPLER_HBG_MIN_HEAP_BYTES || heap_capacity > SIMPLER_HBG_MAX_HEAP_BYTES) {
        LOG_ERROR(
            "HBG heap capacity must be in [%" PRIu64 ", %" PRIu64 "] bytes", uint64_t{SIMPLER_HBG_MIN_HEAP_BYTES},
            uint64_t{SIMPLER_HBG_MAX_HEAP_BYTES}
        );
        return false;
    }
    return true;
}

inline bool resolve_graph_heap_capacity(uint64_t override_value, uint64_t *heap_capacity) {
    *heap_capacity = override_value == 0 ? 256ULL * 1024 * 1024 : override_value;
    return validate_explicit_graph_heap_capacity(*heap_capacity);
}

}  // namespace simpler::hbg
