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

#include "tensor.h"

inline constexpr size_t kProgramInputMaxTensorBytes = 4u * 1024u * 1024u;
inline constexpr size_t kProgramInputMaxSpanBytes = 16u * 1024u * 1024u;

// Contiguous H2D views copy exactly these bytes. Range arithmetic remains
// checked even on the transitional native POD entry path.
inline bool program_h2d_range_valid(const ChipTensor &tensor) {
    if (tensor.ndims == 0 || tensor.ndims > MAX_TENSOR_DIMS || tensor.dtype >= DataType::DATA_TYPE_NUM) return false;
    uint64_t bytes = get_element_size(tensor.dtype);
    for (uint32_t d = 0; d < tensor.ndims; ++d) {
        if (tensor.shapes[d] == 0) return true;
    }
    for (uint32_t d = 0; d < tensor.ndims; ++d) {
        if (bytes > UINT64_MAX / tensor.shapes[d]) return false;
        bytes *= tensor.shapes[d];
    }
    return bytes <= tensor.buffer.size && bytes <= UINT64_MAX - tensor.buffer.addr;
}
