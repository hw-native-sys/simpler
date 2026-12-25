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
    if (args[2] != 0) return;
    const auto &source = *reinterpret_cast<const Tensor *>(args[0]);
    const auto mirror = reinterpret_cast<const Tensor *>(args[1])->slice(0, 1, 3);
    const auto first = wse::urma_write(args, mirror, source, 1);
    const auto second = wse::urma_write(args, mirror, source, 2);
    wse::urma_wait_source(args, second);
    wse::urma_wait_source(args, first);
}
