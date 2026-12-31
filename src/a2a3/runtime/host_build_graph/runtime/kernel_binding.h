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
#include <type_traits>

#include "host_build_graph/graph_execution.h"
#if SIMPLER_DFX
#include "aicpu/args_dump_aicpu.h"
#endif

// One immutable set of entries per recorded Graph, shared by every invocation.
// Child ordinals match GraphSubTask, including dummy nodes. The dump signature,
// when selected, is relative to the row so the launch can relocate as a unit.
struct GraphKernelBinding {
    uint64_t kernel_entries[SUBTASK_SLOT_COUNT]{};
    uint32_t dump_signature_offset{0};
};
static_assert(std::is_standard_layout_v<GraphKernelBinding> && std::is_trivially_copyable_v<GraphKernelBinding>);

inline const GraphKernelBinding *graph_kernel_binding(const ChipTaskSlotState &slot) {
    const auto *execution = static_cast<const GraphExecution *>(slot.graph_context.load(std::memory_order_relaxed));
    if (execution == nullptr) return nullptr;
    const auto &shell = execution->outer_slot->to_payload().argument_source();
    const auto *rows = reinterpret_cast<const uint8_t *>(&shell) + shell.graph_bindings_offset;
    return reinterpret_cast<const GraphKernelBinding *>(rows) + slot.sub_task_local_id;
}

template <class Binding>
inline const ArgsDumpSignature *kernel_dump_signature(const Binding &binding) {
    if (binding.dump_signature_offset == 0) return nullptr;
    return reinterpret_cast<const ArgsDumpSignature *>(
        reinterpret_cast<const uint8_t *>(&binding) + binding.dump_signature_offset
    );
}

#if SIMPLER_DFX
inline void dump_task_arguments(int32_t thread_idx, const ChipTaskSlotState &slot, ArgsDumpStage stage) {
    const auto &payload = slot.to_payload();
    const auto *child = graph_kernel_binding(slot);
    const auto *signature = child ? kernel_dump_signature(*child) : kernel_dump_signature(payload.argument_source());
    if (signature != nullptr) {
        dump_args_for_task<SUBTASK_SLOT_COUNT>(
            thread_idx, slot.to_descriptor(), payload, slot.active_mask, stage, *signature, &payload.dump_metadata
        );
    }
}
#endif
