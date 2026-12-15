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

// Tensor and scalar capacity of a Graph boundary.
inline constexpr int32_t GRAPH_MAX_TENSOR_ARGS = 128;
inline constexpr int32_t GRAPH_MAX_SCALAR_ARGS = 64;

#define CHIP_ALIGN_SIZE 64        // Cache line alignment
#define PACKED_OUTPUT_ALIGN 1024  // Each output in packed buffer aligned to 1024B; gap is padding
#define CHIP_ALIGN_UP(x, align) (((x) + (align) - 1) & ~((align) - 1))
