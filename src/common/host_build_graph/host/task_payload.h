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

#include "host_build_graph/runtime_types.h"
#include "host_build_graph/types.h"
#include "assert_compat.h"

namespace simpler::hbg {

// The caller has bound the argument regions. Counts come from the submit
// arguments because the slot still holds the previous invocation's counts.
inline void prefetch_task_payload(const TaskPayload &payload, int32_t tensor_count, int32_t scalar_count) {
    const simpler::hbg::Tensor *t = payload.tensor_data();
    for (int32_t i = 0; i < tensor_count; i++) {
        __builtin_prefetch(&t[i], 1, 3);
        __builtin_prefetch(reinterpret_cast<const char *>(&t[i]) + 64, 1, 3);
    }
    const uint64_t *s = payload.scalar_data();
    for (int32_t i = 0; i < scalar_count; i += 8) {
        __builtin_prefetch(&s[i], 1, 3);
    }
    __builtin_prefetch(&payload, 1, 3);
    __builtin_prefetch(reinterpret_cast<const char *>(&payload) + 64, 1, 3);
    __builtin_prefetch(reinterpret_cast<const char *>(&payload) + 128, 1, 3);
}

// Copy inputs and inouts, materialize outputs into the assigned heap region,
// and initialize the slot before publishing it to the scheduler.
inline void init_task_payload(
    TaskPayload &payload, const CoreTaskArgs &args, TaskOutputTensors &result, TaskAllocResult &alloc_result,
    OutputLayout &layout
) {
    payload.tensor_count = args.tensor_count();
    payload.scalar_count = args.scalar_count();

    // bind_regions must already have run: an unbound region reads back as null and
    // the stores below would go through it. A count of zero needs no region, so a
    // task with neither argument kind may leave both unbound.
    debug_assert(args.tensor_count() == 0 || payload.tensor_data() != nullptr);
    debug_assert(args.scalar_count() == 0 || payload.scalar_data() != nullptr);

    simpler::hbg::Tensor *dst = payload.tensor_data();
    for (int32_t i = 0; i < args.tensor_count(); i++) {
        if (args.tag(i) != TensorArgType::OUTPUT) {
            dst[i].copy(args.tensor(i).ref());
        } else {
            init_tensor_from_create_info(
                dst[i], args.tensor(i).create_info(),
                reinterpret_cast<void *>(reinterpret_cast<char *>(alloc_result.packed_base) + layout.offsets[i]),
                layout.buffer_sizes[i]
            );
            dst[i].owner_task_id = result.task_id();
            result.materialize_output(dst[i]);
        }
    }
    // A slot is a value, so this is one memcpy of scalar_count entries. The trailing
    // padding of this task's cache-line-aligned region keeps whatever it held --
    // nothing reads past the count.
    args.pack_scalars(payload.scalar_data());

    // Slots are reused. A hidden allocation has no subsequent predicate
    // write, and image packing rebases the predicate of every live slot.
    payload.predicate = DispatchPredicate{};
    payload.dump_metadata = {};
#if SIMPLER_DFX
    payload.dump_metadata.dump_arg_mask = args.dump_arg_mask();
    payload.dump_metadata.dump_arg_flags = args.dump_arg_index_ambiguous_mask();
    std::memcpy(payload.dump_metadata.scalar_dtypes, args.scalar_dtypes(), args.scalar_count() * sizeof(uint8_t));
#endif

    payload.reset_execution_state();
}

}  // namespace simpler::hbg
