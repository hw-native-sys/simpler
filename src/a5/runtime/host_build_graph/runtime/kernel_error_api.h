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

#include "async_context.h"
#include "kernel_error.h"

// Ordinary calls have a lane scratch record, but no permission to register
// deferred completions. Looking up the error channel must not request it.
struct KernelErrorCtx {
    pto2::resident::AsyncWriter writer;
};

inline __aicore__ KernelErrorCtx get_kernel_error_ctx(__gm__ int64_t *args) {
    const GlobalContext global = load_global_context(args);
    return {
        {reinterpret_cast<__gm__ uint8_t *>(global.async_image_address), global.async_image_bytes,
         global.async_generation, global.async_group_offset, global.async_group_index}
    };
}

// Return from kernel_entry immediately, even if a prior error won.
inline __aicore__ bool report_kernel_error(KernelErrorCtx &ctx, KernelErrorCode code, const KernelErrorDetail &detail) {
    if (!is_kernel_error(static_cast<int32_t>(code))) return false;
    auto *lane = simpler::percounter::percounter_current_context();
    if (lane->kernel_error != 0 || lane->global.async_image_address != reinterpret_cast<uint64_t>(ctx.writer.image) ||
        lane->global.async_group_offset != ctx.writer.group_offset ||
        lane->global.async_generation != ctx.writer.generation)
        return false;
    auto *group = pto2::resident::detail::group(ctx.writer);
    if (!group || group->error_code != SIMPLER_ERROR_NONE) return false;
    auto &out = group->kernel_error_detail;
    out.arg_index = detail.arg_index;
    if (detail.arg_index >= 0) {
        out.value = detail.value;
        out.lower = detail.lower;
        out.upper = detail.upper;
    }
    lane->kernel_error = static_cast<uint32_t>(code);
    return true;
}

inline __aicore__ bool report_kernel_error(KernelErrorCtx &ctx, KernelErrorCode code) {
    return report_kernel_error(ctx, code, {0, 0, 0, -1});
}
