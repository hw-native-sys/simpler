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

#include "intrinsic.h"
#include "kernel_error_record.h"

struct KernelErrorCtx {
    __gm__ simpler::percounter::KernelErrorRecord *record;
    uint64_t generation;
};

inline __aicore__ KernelErrorCtx get_kernel_error_ctx(__gm__ int64_t *args) {
    using simpler::percounter::KernelErrorRecord;
    const GlobalContext global = load_global_context(args);
    const auto base = global.async_image_address;
    const auto offset = global.async_group_offset;
    if (!base || global.async_generation == 0 || base > UINTPTR_MAX - global.async_image_bytes ||
        offset > global.async_image_bytes || sizeof(KernelErrorRecord) > global.async_image_bytes - offset ||
        (base + offset) % alignof(KernelErrorRecord) != 0)
        return {};
    return {reinterpret_cast<__gm__ KernelErrorRecord *>(base + offset), global.async_generation};
}

inline __aicore__ bool report_kernel_error(KernelErrorCtx &ctx, KernelErrorCode code, const KernelErrorDetail &detail) {
    if (!is_kernel_error(static_cast<int32_t>(code))) return false;
    auto *lane = simpler::percounter::percounter_current_context();
    if (lane->kernel_error != 0 || !ctx.record || lane->global.async_generation != ctx.generation ||
        lane->global.async_image_address + lane->global.async_group_offset != reinterpret_cast<uint64_t>(ctx.record) ||
        ctx.record->generation != ctx.generation || ctx.record->worker != lane->global.async_group_index)
        return false;
    auto &out = ctx.record->detail;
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
