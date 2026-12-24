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

#include "error_codes.h"

namespace simpler::runtime_status {

// Each slot has a single writer. Publish the detail before the code, and
// leave both untouched if another error has already filled this slot.
template <typename Context, typename WriteDetail>
inline __aicore__ bool record_completion_error(Context &ctx, int32_t code, WriteDetail write_detail) {
    if (code == SIMPLER_ERROR_NONE || !ctx.task_token.is_valid() || ctx.completion_error_code == nullptr ||
        *ctx.completion_error_code != SIMPLER_ERROR_NONE)
        return false;
    write_detail();
    *ctx.completion_error_code = code;
    return true;
}

template <typename Context>
inline __aicore__ bool record_completion_error(Context &ctx, int32_t code) {
    return record_completion_error(ctx, code, []() __aicore__ {});
}

}  // namespace simpler::runtime_status
