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
#include "wse/urma.h"

extern "C" void kernel_entry(int64_t *args) {
    const bool receiver = args[2], read = args[3];
    if (receiver != read) return;

    Tensor src = *reinterpret_cast<const Tensor *>(args[0]);
    Tensor dst = *reinterpret_cast<const Tensor *>(args[1]);
    if (src.is_contiguous && dst.is_contiguous) {
        const uint32_t flat[]{static_cast<uint32_t>(src.numel())};
        const auto count = static_cast<uint32_t>(args[4]);
        src = src.reshape(flat, 1).slice(0, read ? 2 : 0, count + (read ? 2 : 0));
        dst = dst.reshape(flat, 1).slice(0, read ? 0 : 2, count + (read ? 0 : 2));
    }
    const auto event = read ? wse::urma_read(args, dst, src, 0) : wse::urma_write(args, dst, src, 1);
    wse::urma_wait_source(args, event);
}
