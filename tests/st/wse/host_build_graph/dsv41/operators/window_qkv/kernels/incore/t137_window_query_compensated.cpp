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
#include "kernel.h"

extern "C" void kernel_entry(int64_t *args) {
    auto *local = bytes(args[2]);
    auto *input = bytes(args[1]);
    QProjectionArgs a{
        {reinterpret_cast<F8 *>(input + layout::QR_INPUT), reinterpret_cast<E8 *>(input + layout::QR_SCALES),
         reinterpret_cast<F8 *>(local), reinterpret_cast<E8 *>(local + (layout::SQ - layout::WQ))},
        reinterpret_cast<float *>(bytes(args[3])),
        reinterpret_cast<BF *>(bytes(args[0]))
    };
    const unsigned pe = get_pe_id();
    project_query<QueryAccumulator>(pe, a);
}
