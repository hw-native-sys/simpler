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

namespace simpler::hbg {

// The Calendar carries two byte counts in uint16_t: whole descriptor records and whole argument lines.
inline constexpr uint32_t KERNEL_ARGUMENT_LINE = 64;
inline constexpr uint32_t KERNEL_TENSOR_STRIDE = 128;
inline constexpr int32_t KERNEL_TENSOR_LIMIT = UINT16_MAX / KERNEL_TENSOR_STRIDE;
inline constexpr int32_t KERNEL_ARGUMENT_LIMIT =
    UINT16_MAX / KERNEL_ARGUMENT_LINE * KERNEL_ARGUMENT_LINE / sizeof(uint64_t);

inline constexpr bool kernel_args_fit(int32_t tensors, int32_t scalars) {
    return tensors >= 0 && tensors <= KERNEL_TENSOR_LIMIT && scalars >= 0 && scalars <= KERNEL_ARGUMENT_LIMIT - tensors;
}

// Zero denotes an invalid shape. A callable with no arguments still needs a non-null, aligned address.
inline constexpr uint32_t kernel_vector_bytes(int32_t tensors, int32_t scalars) {
    if (!kernel_args_fit(tensors, scalars)) return 0;
    const uint32_t bytes = static_cast<uint32_t>(tensors + scalars) * sizeof(uint64_t);
    return bytes == 0 ? KERNEL_ARGUMENT_LINE : (bytes + KERNEL_ARGUMENT_LINE - 1) & ~(KERNEL_ARGUMENT_LINE - 1);
}

}  // namespace simpler::hbg
