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

#include "task_interface/tensor_geometry.h"

namespace simpler::hbg {

// Byte range relative to the buffer base. Empty views have no storage
// requirement even when their logical origin lies outside the allocation.
struct TensorSpan {
    uint64_t offset;
    uint64_t bytes;
};

template <typename View>
inline bool tensor_view_span(const View &view, TensorSpan &span) {
    const uint64_t width = get_element_size(view.dtype);
    if (view.ndims == 0 || view.ndims > MAX_TENSOR_DIMS || !width) return false;
    bool valid_strides = true;
    for (uint32_t d = 0; d < view.ndims; ++d) {
        if (!view.shapes[d]) {
            span = {};
            return true;
        }
        valid_strides &= view.strides[d] != 0;
    }
    if (!valid_strides) return false;
    span.offset = tensor_mul_sat(view.start_offset, width);
    span.bytes = view_extent_bytes(view.shapes, view.strides, view.ndims, view.dtype);
    return span.bytes != TENSOR_EXTENT_UNREPRESENTABLE && span.bytes <= UINT64_MAX - span.offset;
}

}  // namespace simpler::hbg
