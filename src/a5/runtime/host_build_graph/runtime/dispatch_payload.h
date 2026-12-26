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

#include "kernel_args.h"

namespace simpler::percounter {

// A transient view of the run's main vectors, excluding the separately bounded replica tail.
struct CalendarArgumentPool {
    uint64_t base;
    uint64_t bytes;

    uint64_t address(uint32_t line, uint32_t size) const {
        const uint64_t offset = static_cast<uint64_t>(line) * simpler::hbg::KERNEL_ARGUMENT_LINE;
        if (size == 0 || base == 0 || base % simpler::hbg::KERNEL_ARGUMENT_LINE != 0 || bytes > UINT64_MAX - base ||
            offset > bytes || size > bytes - offset)
            return 0;
        return base + offset;
    }
};

}  // namespace simpler::percounter
