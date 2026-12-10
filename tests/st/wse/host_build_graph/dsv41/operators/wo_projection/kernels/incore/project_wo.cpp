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
#include "common.h"
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &shared = *reinterpret_cast<const Tensor *>(args[1]);
    auto *base = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    auto *partials = reinterpret_cast<float *>(shared.buffer.addr + shared.start_offset);
    wo_projection::project_wo(args, base, partials, static_cast<unsigned>(args[2]), static_cast<unsigned>(args[3]));
}
