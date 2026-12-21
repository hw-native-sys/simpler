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
#include "orchestration_api.h"

namespace dsv41 {
inline constexpr unsigned CoreListWords = 2;

// Twelve 5-bit physical Core IDs per word, in logical Block order.
struct CoreList {
    uint64_t words[CoreListWords];

    CoreList(const ChipTaskArgs &args, unsigned scalar_base) :
        words{args.scalar<uint64_t>(scalar_base), args.scalar<uint64_t>(scalar_base + 1)} {}

    unsigned core_at(unsigned block) const {
        return static_cast<unsigned>((words[block / 12] >> (5 * (block % 12))) & 31);
    }

    uint32_t mask(unsigned count) const {
        uint32_t result = 0;
        for (unsigned block = 0; block < count; ++block)
            result |= uint32_t{1} << core_at(block);
        return result;
    }
};
}  // namespace dsv41
