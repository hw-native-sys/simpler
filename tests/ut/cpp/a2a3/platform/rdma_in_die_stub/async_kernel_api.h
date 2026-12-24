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

#include "platform_comm/async/completion_token.h"

// The in-die submit test scripts device operations and records each
// registration from the real slab writer to detect duplicate submissions.
using CompletionToken = simpler::comm::async::CompletionToken;
inline constexpr uint32_t MAX_COMPLETIONS_PER_TASK = 64;
struct AsyncCtx {
    struct Token {
        bool is_valid() const { return true; }
    } task_token;
    uint32_t *completion_count;
    int32_t *completion_error_code;
    CompletionToken *completion_entries;
    uint32_t completion_capacity;
};
inline bool async_ctx_is_deferred(const AsyncCtx &) { return true; }
inline bool register_completion_condition(AsyncCtx &ctx, const CompletionToken &token) {
    if (*ctx.completion_count >= ctx.completion_capacity) return false;
    ctx.completion_entries[(*ctx.completion_count)++] = token;
    return true;
}
namespace pto2::detail {
inline void defer_error(AsyncCtx &ctx, int32_t error) { *ctx.completion_error_code = error; }
inline void defer_flush(AsyncCtx &) {}
}  // namespace pto2::detail
#include "platform_comm/async/slab_writer.h"
