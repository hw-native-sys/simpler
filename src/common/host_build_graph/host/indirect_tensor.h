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

#include "host_build_graph/host/graph_cache.h"
#include "host_build_graph/tensor.h"

namespace simpler::hbg {

// The view is borrowed through submit. The writable Host address word is
// borrowed through prepare, including any retries waiting for device memory.
struct IndirectTensorInput {
    const Tensor &view;
    uint64_t &address;
};

// Owned by one bind. A view starts at an interior byte of its backing buffer.
struct IndirectTensorUse {
    uint64_t *slot;
    uint64_t view_address;
    int32_t task;
    uint32_t buffer_index{UINT32_MAX};
    uint64_t geometry_signature{0};
};

// An indirect view can expire when submit returns. Retain its geometry for
// matching duration profiles without retaining the caller's tensor.
inline uint64_t tensor_geometry_signature(const Tensor &tensor) {
    uint64_t hash = graph_hash_bytes(1469598103934665603ULL, &tensor.dtype, sizeof(tensor.dtype));
    hash = graph_hash_bytes(hash, &tensor.ndims, sizeof(tensor.ndims));
    hash = graph_hash_bytes(hash, tensor.shapes, tensor.ndims * sizeof(tensor.shapes[0]));
    return graph_hash_bytes(hash, tensor.strides, tensor.ndims * sizeof(tensor.strides[0]));
}

}  // namespace simpler::hbg
