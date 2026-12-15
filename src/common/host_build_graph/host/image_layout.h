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

#include "host_build_graph/shared_memory.h"

namespace sm_layout {

// How many slots and how many pool elements a layout is dimensioned for.
struct ImageExtents {
    uint64_t slots;
    uint64_t fanin_elems;
    uint64_t tensor_elems;
    uint64_t scalar_elems;
};

// The mirror the orchestrator writes into: `max_tasks` slots, every pool sized so the
// worst case cannot overflow a bump — max_tasks tasks each at their full cap. That
// bound is what lets prepare_task advance a cursor with no capacity check.
inline ImageExtents mirror_extents(uint64_t max_tasks) noexcept {
    return ImageExtents{
        max_tasks,
        max_tasks * CHIP_MAX_FANIN,
        max_tasks * MAX_TENSOR_ARGS,
        max_tasks * MAX_SCALAR_ARGS,
    };
}

inline SegmentOffsets segment_offsets(const ImageExtents &mirror) noexcept {
    return segment_offsets(
        mirror.slots, mirror.fanin_elems * sizeof(int32_t), mirror.tensor_elems * sizeof(simpler::hbg::Tensor),
        mirror.scalar_elems * sizeof(uint64_t)
    );
}

inline SegmentOffsets segment_offsets(uint64_t max_tasks) noexcept {
    return segment_offsets(mirror_extents(max_tasks));
}

// What a bind actually holds, for the shipped image's extents. Each pool ships only the
// prefix its cursor reached, which is why a run of narrow tasks ships a small fraction
// of the mirror's pools.
struct BindUsage {
    uint64_t submitted_tasks;
    uint64_t fanin_elems;
    uint64_t tensor_elems;
    uint64_t scalar_elems;
};

inline SegmentOffsets image_segment_offsets(const BindUsage &used) noexcept {
    return segment_offsets(
        live_slot_pitch(used.submitted_tasks), used.fanin_elems * sizeof(int32_t),
        used.tensor_elems * simpler::hbg::KERNEL_TENSOR_BYTES, used.scalar_elems * sizeof(uint64_t)
    );
}

}  // namespace sm_layout
