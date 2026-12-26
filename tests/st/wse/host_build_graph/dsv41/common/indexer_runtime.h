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

#include "orchestration/native_arguments.h"
#include "orchestration/composition.h"
#include "indexer_exchange.h"
#include "bindings.h"
#include "wse/chip_arg_limits.h"

namespace dsv41::indexer {
inline constexpr int RootWindows = 4 * 30;
static_assert(RootWindows <= wse::ChipArgLimits::kMaxTensorArgs);
inline void validate(const ChipTaskArgs &args) {
    if (args.tensor_count() != RootWindows || args.scalar_count())
        throw std::invalid_argument("Indexer root requires all 120 physical windows");
}
}  // namespace dsv41::indexer
