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

#include <cstring>
#include <new>

#include "dispatch_payload.h"
#include "scheduler/wire_types.h"
#include "host_build_graph/shared_memory.h"

namespace simpler::percounter {

inline CalendarArgumentPool calendar_argument_pool(PercounterControl &control) {
    const auto offset = control.args_pool_offset;
    if (offset < sizeof(control) || offset > control.image_bytes ||
        control.args_pool_bytes > control.image_bytes - offset ||
        offset > UINT64_MAX - reinterpret_cast<uint64_t>(&control))
        return {};
    return {reinterpret_cast<uint64_t>(&control) + offset, control.args_pool_bytes};
}

// A Graph shell has mutable execution state and remains indexed by its outer task id.
inline constexpr uint64_t calendar_working_bytes(uint64_t tasks) {
    return sizeof(SharedMemoryHeader) + tasks * sizeof(ChipTaskStorage);
}

inline void bind_calendar_graph_shell(ChipTaskStorage &shell, const ChipTaskStorage &source) {
    new (&shell) ChipTaskStorage{};
    shell.bind_initial_task(source);
    shell.slot.reset_execution_state();
    shell.payload.reset_execution_state();
}

// The destination is the final kernel vector. Only the descriptors' addresses cross into this pool.
inline void write_kernel_arguments(
    uint64_t *args, uint64_t descriptor_base, uint32_t tensors, const uint64_t *scalar_data, uint32_t scalars
) {
    for (uint32_t j = 0; j < tensors; ++j)
        args[j] = descriptor_base + uint64_t{j} * sizeof(simpler::hbg::Tensor);
    if (scalars) std::memcpy(args + tensors, scalar_data, scalars * sizeof(uint64_t));
}

inline bool bind_calendar_launch_arguments(const CalendarArgumentPool &pool, const ChipTaskStorage &source) {
    const auto &payload = source.payload;
    const uint32_t bytes = simpler::hbg::kernel_vector_bytes(payload.tensor_count, payload.scalar_count);
    const auto target = pool.address(source.task.kernel_args_line, bytes);
    if (!target || bytes != source.task.kernel_args_bytes) return false;
    write_kernel_arguments(
        reinterpret_cast<uint64_t *>(target), reinterpret_cast<uint64_t>(payload.tensor_data()), payload.tensor_count,
        payload.scalar_data(), payload.scalar_count
    );
    return true;
}

}  // namespace simpler::percounter
