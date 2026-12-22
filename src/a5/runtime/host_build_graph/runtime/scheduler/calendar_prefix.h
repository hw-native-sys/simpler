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

#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

inline constexpr uint32_t CALENDAR_DEFER_CREDIT = 1U << 24;

inline constexpr bool calendar_chain_fits(uint32_t used, uint32_t demand) {
    return (used >> 24) + (demand >> 24) <= 8 &&
           (demand & CALENDAR_COUNT_MASK) <= CALENDAR_COUNT_MASK - (used & CALENDAR_COUNT_MASK);
}

inline constexpr uint32_t calendar_prefix_stride(uint32_t slots) {
    // The second half holds the current Graph's incoming bases, or the
    // free-list scratch when the capacity check selected split chains.
    const uint64_t size = ((slots * 2ULL + 1) * sizeof(uint32_t) + 127) & ~uint64_t{127};
    return size <= UINT32_MAX ? static_cast<uint32_t>(size) : 0;
}

}  // namespace simpler::percounter
