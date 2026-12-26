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
#include <type_traits>
#include "task_interface/callable_limits.h"
#include "task_interface/task_args.h"

namespace wse {

struct ChipArgLimits {
    static constexpr int kMaxTensorArgs = 1024;
    static constexpr int kMaxScalarArgs = 512;
    static constexpr int kMaxSignatureArgs = kMaxTensorArgs + kMaxScalarArgs;

    static void validate_signature(size_t count, size_t scalars) {
        validate_chip_signature_counts(count, scalars, kMaxTensorArgs, kMaxScalarArgs);
    }
};

using ChipArgs = TaskArgsTpl<ChipTensor, uint64_t, ChipArgLimits::kMaxTensorArgs, ChipArgLimits::kMaxScalarArgs>;
static_assert(std::is_standard_layout_v<ChipArgs> && std::is_trivially_copyable_v<ChipArgs>);
static_assert(offsetof(ChipArgs, scalars_) == ChipArgLimits::kMaxTensorArgs * sizeof(ChipTensor));
static_assert(offsetof(ChipArgs, scalar_count_) + sizeof(int32_t) == sizeof(ChipArgs));

}  // namespace wse
