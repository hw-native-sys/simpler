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

namespace simpler::hbg {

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

// Resolve the immutable upper-bound HBG GM heap cap for a context. Backing
// grows on demand up to this cap rather than reserving the cap upfront.
inline bool resolve_graph_heap_capacity(uint64_t override_value, uint64_t *heap_capacity) {
    *heap_capacity = override_value == 0 ? 256ULL * 1024 * 1024 : override_value;
    if (*heap_capacity < 1024 || *heap_capacity > MAX_HEAP_CAPACITY) {
        LOG_ERROR("HBG heap capacity must be in [1024, %" PRIu64 "] bytes", uint64_t{MAX_HEAP_CAPACITY});
        return false;
    }
    return true;
}

// Quantize a demand-driven HBG heap growth request without exceeding `cap_bytes`.
// Small requests stay exact so tight-budget workloads and unit tests pay no
// quantization overhead; medium and large requests step up in 64 KiB / 2 MiB
// increments to amortize repeated growth across gradually increasing shapes.
inline uint64_t quantize_graph_heap_growth(uint64_t required_bytes, uint64_t cap_bytes) noexcept {
    if (required_bytes == 0) return 0;
    if (required_bytes >= cap_bytes) return cap_bytes;
    constexpr uint64_t kSmallExactLimit = 64ULL * 1024;
    constexpr uint64_t kMediumLimit = 2ULL * 1024 * 1024;
    constexpr uint64_t kMediumStep = 64ULL * 1024;
    constexpr uint64_t kLargeStep = 2ULL * 1024 * 1024;
    if (required_bytes <= kSmallExactLimit) return required_bytes;
    const uint64_t step = required_bytes <= kMediumLimit ? kMediumStep : kLargeStep;
    const uint64_t rem = required_bytes % step;
    if (rem == 0) return required_bytes;
    const uint64_t pad = step - rem;
    if (pad >= cap_bytes - required_bytes) return cap_bytes;
    return required_bytes + pad;
}

}  // namespace simpler::hbg
