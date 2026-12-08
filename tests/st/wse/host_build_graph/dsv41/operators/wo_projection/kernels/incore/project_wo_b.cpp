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
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = own_arena(args);
    for (unsigned col = 1280 * get_pe_id(); col < 1280 * (get_pe_id() + 1); col += 32)
        project<128, 5120>(arena, wo::Q, wo::S, wo::Wb, wo::Sb, col, reinterpret_cast<float *>(arena + wo::Partial));
    record(args, 1);
}
