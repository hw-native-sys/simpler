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

#include "arg_direction.h"

using ArgsDumpArgMask = uint64_t;

// Bitmask stored with each task when orchestration selects specific
// tensor/scalar arguments for dump. Bit N corresponds to the payload argument
// index: tensors first, then scalars.
constexpr ArgsDumpArgMask ARGS_DUMP_ARG_MASK_NONE = 0;
constexpr uint32_t ARGS_DUMP_ARG_MASK_BITS = 64;
constexpr uint8_t ARGS_DUMP_RECORD_FLAG_ARG_INDEX_AMBIGUOUS = 1u << 0;

struct ArgsDumpTaskMetadata {
    ArgsDumpArgMask dump_arg_mask{ARGS_DUMP_ARG_MASK_NONE};
    ArgsDumpArgMask dump_arg_flags{ARGS_DUMP_ARG_MASK_NONE};
    // A wide HBG record has a byte offset relative to the owning extension pool,
    // Graph image or scheduler dump image. Its masks above are OR-reductions.
    union {
        uint8_t scalar_dtypes[CORE_MAX_SCALAR_ARGS]{};
        uint64_t extension_offset;
    };
};

static_assert(std::is_trivially_copyable_v<ArgsDumpTaskMetadata>);
static_assert(std::is_standard_layout_v<ArgsDumpTaskMetadata>);
static_assert(sizeof(ArgsDumpTaskMetadata) == 32);

// Extensions contain [wide output words][selected words][ambiguous words][scalar types].
// Output words are populated by AICPU and observed by AICore at the output boundary.
struct ArgsDumpExtensionLayout {
    uint32_t outputs;
    uint32_t masks;
    uint32_t words;
};

constexpr ArgsDumpExtensionLayout args_dump_extension_layout(uint32_t tensors, uint32_t scalars) {
    const uint32_t count = tensors + scalars;
    if (count <= ARGS_DUMP_ARG_MASK_BITS && scalars <= CORE_MAX_SCALAR_ARGS) return {};
    const uint32_t outputs = tensors > ARGS_DUMP_ARG_MASK_BITS ? (tensors + 63) / 64 : 0;
    const uint32_t masks = (count + 63) / 64;
    return {outputs, masks, outputs + 2 * masks + (scalars + 7) / 8};
}
