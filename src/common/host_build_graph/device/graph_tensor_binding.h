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

#include "host_build_graph/device/include/hbg_device_tensor.h"
#include "host_build_graph/graph.h"
#include "host_build_graph/tensor_span.h"

// Resolve a recorded parameter origin or a heap offset against one invocation.
// Both the native PE path and the AICPU materializer consume the same records.
inline bool graph_bind_kernel_tensor(
    simpler::hbg::TensorFields &tensor, const simpler::hbg::Tensor *boundary_tensors, uint32_t boundary_count,
    uint64_t heap_base, uint64_t heap_bytes, simpler::hbg::TensorSpan &span
) {
    const auto reference = tensor.buffer.addr;
    uint64_t capacity;
    if (reference & GRAPH_PARAMETER_TAG) {
        const auto index = reference & ~GRAPH_PARAMETER_TAG;
        if (index >= boundary_count || boundary_tensors == nullptr) return false;
        const simpler::hbg::TensorFields &boundary = boundary_tensors[index];
        simpler::hbg::TensorSpan boundary_span;
        if (tensor.start_offset > UINT64_MAX - boundary.start_offset ||
            !simpler::hbg::tensor_view_span(boundary, boundary_span))
            return false;
        capacity = boundary_span.offset + boundary_span.bytes;
        tensor.buffer.addr = boundary.buffer.addr;
        tensor.start_offset += boundary.start_offset;
    } else {
        if (reference > heap_bytes || reference > UINT64_MAX - heap_base) return false;
        capacity = heap_bytes - reference;
        tensor.buffer.addr += heap_base;
    }
    if (!simpler::hbg::tensor_view_span(tensor, span)) return false;
    const auto end = span.offset + span.bytes;
    return end <= capacity && end <= UINT64_MAX - tensor.buffer.addr;
}
