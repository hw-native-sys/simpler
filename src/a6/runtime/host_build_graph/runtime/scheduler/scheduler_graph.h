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

#include "common/lane_mask.h"
#include "common/platform_config.h"
#include "task_image_predicate.h"
#include "kernel_error.h"
#include "scheduler_types.h"

enum class SchedulerGraphResult : uint64_t {
    OK = 0,
    EMPTY = 1,
    INVALID_TASK_COUNT = 2,
    INVALID_TASK_ID = 3,
    UNSUPPORTED_SHAPE = 5,
    INVALID_ARGUMENTS = 6,
    INVALID_CALLABLE = 7,
    INVALID_FANIN_COUNT = 8,
    INVALID_FANIN_ID = 9,
    TIMEOUT = 10,
    ASYNC_COMPLETION_INVALID = 11,
    ASYNC_WAIT_OVERFLOW = 12,
    ASYNC_REGISTRATION_FAILED = 13,
    KERNEL_INVALID_OUTPUT = static_cast<uint64_t>(KernelErrorCode::INVALID_OUTPUT),
    KERNEL_INDEX_OUT_OF_RANGE = static_cast<uint64_t>(KernelErrorCode::INDEX_OUT_OF_RANGE),
    KERNEL_NON_FINITE_VALUE = static_cast<uint64_t>(KernelErrorCode::NON_FINITE_VALUE),
};

inline __aicore__ bool
scheduler_dispatch_predicate_metadata_valid(uint64_t address, uint8_t element_size, uint8_t operation) {
    if (operation == 0) return true;
    const bool valid_width = element_size == 1 || element_size == 2 || element_size == 4 || element_size == 8;
    return operation <= 6 && valid_width && address != 0 && (address & (static_cast<uint64_t>(element_size) - 1)) == 0;
}
