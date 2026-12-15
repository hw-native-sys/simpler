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

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "task_interface/data_type.h"

namespace simpler::hbg {

// Graph sections have fundamental alignment. Each bound descriptor occupies
// one aligned cache line and has the same field offsets as its image record.
struct TensorFields {
    struct {
        uint64_t addr;
    } buffer;
    uint64_t start_offset;
    uint32_t shapes[MAX_TENSOR_DIMS];
    uint32_t strides[MAX_TENSOR_DIMS];
    uint8_t ndims;
    DataType dtype;
    bool is_contiguous;
    uint8_t reserved[5];
};

static_assert(std::is_standard_layout_v<TensorFields> && std::is_trivially_copyable_v<TensorFields>);
inline constexpr size_t KERNEL_TENSOR_BYTES = sizeof(TensorFields);
static_assert(KERNEL_TENSOR_BYTES == 64 && alignof(TensorFields) == 8);
static_assert(offsetof(TensorFields, shapes) == 16 && offsetof(TensorFields, strides) == 36);
static_assert(offsetof(TensorFields, ndims) == 56 && offsetof(TensorFields, is_contiguous) == 58);

}  // namespace simpler::hbg
